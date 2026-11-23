import * as vscode from 'vscode';
import * as cp from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as readline from 'readline';

// Protocol: see crates/vscode-bridge/src/lib.rs.
type SpeechKind = 'plan' | 'narrate' | 'explain' | 'ack';
type OrchMsg =
    | { type: 'start' }
    | { type: 'token'; text: string }
    | { type: 'narrate'; id: number; kind: SpeechKind; text: string; speak: boolean; audio_wav_b64?: string }
    | { type: 'insert'; at: string }
    | { type: 'replace'; search: string }
    | { type: 'end_replace' }
    | { type: 'transcript'; text: string }
    | { type: 'stats'; model_tps: number }
    | { type: 'status'; state: string; text: string; progress?: number }
    | { type: 'done' }
    | { type: 'error'; message: string }
    | { type: 'show'; target: string }
    | { type: 'open'; path: string }
    | { type: 'diagram'; source: string }
    | { type: 'check_in'; id: number }
    | { type: 'pong' };

let orch: cp.ChildProcess | undefined;
let status: vscode.StatusBarItem;
let log: vscode.OutputChannel;
let panel: vscode.WebviewPanel | undefined;

// ── Typing session ───────────────────────────────────────────────────────────
// Offsets are kept valid across user edits made above the typing position.
let doc: vscode.TextDocument | undefined;
let offset = 0;          // where the next token is inserted
let lineStart = 0;       // start of the line currently being typed (rolled back on interrupt)
let narrateStart = 0;    // start of the code covered by the current narration (highlighted)
let applied = 0;         // Token messages applied this run (reported on interrupt)
let returnTo: number | undefined;   // where typing was before jumping up to the imports
let accepting = false;   // false between an interrupt and the next run's 'start'
let generating = false;
let recording = false;
let echoes = 0;          // our own edits still to be seen in onDidChangeTextDocument
let chain: Promise<unknown> = Promise.resolve();
let modelTps = 0;
let lastStatus = '';     // the backend's latest "what's happening" message
let awaitingRedirect = false;   // interrupted, waiting for what to change (spoken or typed)
let awaitingCheckIn: number | undefined;   // step mode: "does that make sense?" asked, waiting for the answer
let manualMode = false;   // step mode (check-ins) vs auto mode; remembered between sessions
let explaining = false;   // the current run walks through code instead of writing it
let memento: vscode.Memento | undefined;

const YES = /^(yes|yeah|yep|yup|sure|ok(ay)?|got it|makes sense|that makes sense|continue|go on|go ahead|keep going|next|sounds good|right|perfect|great|cool|uh[- ]?huh|mm+[- ]?hmm*)\b/i;

/** "Yes, keep going" to a check-in (short and affirmative), as opposed to a question or a change. */
function isGoAhead(text: string): boolean {
    const t = text.trim().replace(/[.!]+$/, '');
    return t.split(/\s+/).length <= 6 && YES.test(t) && !t.includes('?') && !/\b(but|why|how|what|instead|change)\b/i.test(t);
}

const shown = vscode.window.createTextEditorDecorationType({
    backgroundColor: new vscode.ThemeColor('editor.findMatchHighlightBackground'),
    isWholeLine: true,
    overviewRulerColor: new vscode.ThemeColor('editorOverviewRuler.findMatchForeground'),
    overviewRulerLane: vscode.OverviewRulerLane.Center,
});
const pendingAdded = vscode.window.createTextEditorDecorationType({
    backgroundColor: new vscode.ThemeColor('diffEditor.insertedLineBackground'),
    isWholeLine: true,
    overviewRulerColor: new vscode.ThemeColor('editorOverviewRuler.addedForeground'),
    overviewRulerLane: vscode.OverviewRulerLane.Left,
});

// What the mic circle shows: border spins while thinking or waiting, pulses while speaking.
type UiState = 'idle' | 'thinking' | 'speaking' | 'typing' | 'listening' | 'asking';
let uiState: UiState = 'idle';
let lastTokenAt = 0;
const snapshots = new Map<string, string>();   // each file's text before DuckyCode first touched it (Reset)

function setUi(state: UiState) {
    uiState = state;
    const ed = codeEditor();
    postPanel({ type: 'ui', state, generating, canReset: !!ed && snapshots.has(ed.document.uri.toString()) });
}

function snapshot(document: vscode.TextDocument) {
    const key = document.uri.toString();
    if (!snapshots.has(key)) { snapshots.set(key, document.getText()); saveBaseline(); }
}

// The originals are kept in the workspace's storage, so Undo still goes back to the code from before DuckyCode's
// first change after VS Code is reloaded (or the extension updated) in between.
let workspaceState: vscode.Memento | undefined;
function saveBaseline() {
    void workspaceState?.update('duckyCode.snapshots', Object.fromEntries(snapshots));
    void workspaceState?.update('duckyCode.created', [...created]);
}
function loadBaseline() {
    const snaps = workspaceState?.get<Record<string, string>>('duckyCode.snapshots', {}) ?? {};
    for (const [k, v] of Object.entries(snaps)) { snapshots.set(k, v); }
    for (const c of workspaceState?.get<string[]>('duckyCode.created', []) ?? []) { created.add(c); }
}

/** An in-progress replace: the cursor glides over unchanged old lines and retypes from the first change. */
interface ReplaceState {
    start: number;        // where the replaced region begins
    original: string;     // the old text, to restore if interrupted
    old: string[];        // old lines not yet consumed (they still sit in the document at `offset`)
    held: string;         // replacement characters held while they still match the next old line
    gliding: boolean;
}
let rep: ReplaceState | undefined;

const ghost = vscode.window.createTextEditorDecorationType({
    after: { contentText: '▍', color: new vscode.ThemeColor('editorCursor.foreground') },
});
const narrated = vscode.window.createTextEditorDecorationType({
    backgroundColor: new vscode.ThemeColor('editor.wordHighlightBackground'),
});
const removing = vscode.window.createTextEditorDecorationType({
    backgroundColor: new vscode.ThemeColor('diffEditor.removedTextBackground'),
    textDecoration: 'line-through',
});

export function activate(ctx: vscode.ExtensionContext) {
    memento = ctx.globalState;
    workspaceState = ctx.workspaceState;
    loadBaseline();
    manualMode = ctx.globalState.get<boolean>('duckyCode.manual', false);
    log = vscode.window.createOutputChannel('DuckyCode');
    status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 100);
    status.command = 'duckyCode.openPanel';
    setStatus('$(comment-discussion) DuckyCode');
    status.show();
    ctx.subscriptions.push(
        log, status,
        vscode.commands.registerCommand('duckyCode.openPanel', () => openPanel(ctx)),
        vscode.commands.registerCommand('duckyCode.startDemo', startDemo),
        vscode.commands.registerCommand('duckyCode.writeCode', writeCode),
        vscode.commands.registerCommand('duckyCode.interject', toggleMic),
        vscode.commands.registerCommand('duckyCode.pushToTalk', pushToTalk),
        vscode.commands.registerCommand('duckyCode.interrupt', () => interrupt('typed')),
        vscode.commands.registerCommand('duckyCode.stop', stopAll),
        vscode.commands.registerCommand('duckyCode.togglePlay', () => generating ? stopAll() : startDemo()),
        vscode.commands.registerCommand('duckyCode.say', (text: string) => sayText(String(text ?? ''))),
        vscode.commands.registerCommand('duckyCode.reset', () => undoEdits()),
        vscode.commands.registerCommand('duckyCode.explain', explainCode),
        vscode.commands.registerCommand('duckyCode.reviewOvernight', reviewOvernight),
        vscode.commands.registerCommand('duckyCode.clear', clearConversation),
        vscode.commands.registerCommand('duckyCode.acceptEdits', acceptEdits),
        vscode.commands.registerCommand('duckyCode.undoEdits', () => undoEdits()),
        vscode.commands.registerCommand('duckyCode.toggleMode', () => setManual(!manualMode)),
        vscode.commands.registerCommand('duckyCode.continue', continueRun),
        vscode.commands.registerCommand('duckyCode.stopServer', stopOrchestrator),
        vscode.workspace.onDidChangeTextDocument(onEdit),
        vscode.workspace.onDidChangeTextDocument(e => {
            if (e.document === codeEditor()?.document) { schedulePrime(); }
        }),
        vscode.workspace.onDidSaveTextDocument(() => schedulePrime(0)),
        vscode.window.onDidChangeActiveTextEditor(e => {
            if (e && e.document.uri.scheme !== 'output') { lastEditor = e; }
            schedulePrime(0);
        }),
    );
    lastEditor = vscode.window.activeTextEditor;
    // Typing that stalls (the model is still working on the next part) shows as thinking again.
    const watchdog = setInterval(() => {
        if (generating && uiState === 'typing' && Date.now() - lastTokenAt > 1500) { setUi('thinking'); }
    }, 400);
    ctx.subscriptions.push({ dispose: () => clearInterval(watchdog) });
    schedulePrime(0);
}

// Clicking a button in the DuckyCode panel moves focus to the panel, which leaves VS Code with no active text
// editor; commands then act on the code editor that was used last.
let lastEditor: vscode.TextEditor | undefined;

function codeEditor(): vscode.TextEditor | undefined {
    const active = vscode.window.activeTextEditor;
    if (active && active.document.uri.scheme !== 'output') { return active; }
    if (lastEditor && !lastEditor.document.isClosed) {
        // The same document may now be shown by a different editor object; prefer a visible one.
        return vscode.window.visibleTextEditors.find(e => e.document === lastEditor!.document) ?? lastEditor;
    }
    return undefined;
}

export function deactivate() {
    orch?.kill();
}

// ── Prompt layout and keeping it prefilled ───────────────────────────────────
// The prompt is [system][file][cursor hint][request]. The first two do not depend on the cursor, so they
// are prefilled in the background whenever the file changes; a request then only prefills a few dozen tokens.

const WINDOW_STEP = 100;   // large files are sent as a window whose start moves in steps, so it stays cached
let primeTimer: NodeJS.Timeout | undefined;
let lastPrimed = '';

function cfg() {
    return vscode.workspace.getConfiguration('duckyCode');
}

function fileContext(document: vscode.TextDocument, cursorLine: number): { text: string; start: number } {
    const max = cfg().get<number>('contextLines', 300);
    // Always \n line breaks, so the prompt (and its cached prefix) is the same before and after useLf().
    if (document.lineCount <= max) { return { text: document.getText().replace(/\r\n/g, '\n'), start: 0 }; }
    const start = Math.max(0, Math.floor((cursorLine - max / 2) / WINDOW_STEP) * WINDOW_STEP);
    const end = Math.min(document.lineCount, start + max);
    return { text: document.getText(new vscode.Range(start, 0, end, 0)).replace(/\r\n/g, '\n'), start };
}

// The rest of the repository goes to the model too (small repos only), so it can open, show and change other
// files. Sorted by path, so the prompt prefix stays the same and stays cached.
const REPO_GLOB = '**/*.{py,js,jsx,ts,tsx,rs,go,java,rb,c,h,cpp,hpp,cs,md,toml,yaml,yml,json,cfg,ini}';
const REPO_EXCLUDE = '**/{node_modules,.git,.venv,venv,__pycache__,dist,build,out,target,.vscode,.idea}/**';

interface RepoFile { path: string; text: string }

async function repoFiles(current?: vscode.Uri): Promise<RepoFile[]> {
    if (!vscode.workspace.workspaceFolders?.length) { return []; }
    const budget = cfg().get<number>('repoChars', 24000);
    let uris: vscode.Uri[] = [];
    try { uris = await vscode.workspace.findFiles(REPO_GLOB, REPO_EXCLUDE, 80); } catch { return []; }
    const files: RepoFile[] = [];
    for (const u of uris) {
        if (current && u.toString() === current.toString()) { continue; }
        const open = vscode.workspace.textDocuments.find(d => d.uri.toString() === u.toString());
        let text: string;
        if (open) {
            text = open.getText();
        } else {
            try {
                const bytes = await vscode.workspace.fs.readFile(u);
                if (bytes.length > 12000) { continue; }
                text = Buffer.from(bytes).toString('utf8');
            } catch { continue; }
        }
        if (text.length > 12000 || text.includes('\u0000') || !text.trim()) { continue; }
        files.push({ path: relPath(u), text: text.replace(/\r\n/g, '\n') });
    }
    files.sort((a, b) => a.path.localeCompare(b.path));
    let total = 0;
    return files.filter(f => (total += f.text.length + f.path.length + 16) <= budget);
}

function relPath(uri: vscode.Uri): string {
    return vscode.workspace.asRelativePath(uri, false).replace(/\\/g, '/');
}

/** Where a file the model names lives (relative to the workspace), or undefined if it would leave it. */
function resolveRepoPath(p: string): vscode.Uri | undefined {
    const root = (doc && vscode.workspace.getWorkspaceFolder(doc.uri)) ?? vscode.workspace.workspaceFolders?.[0];
    const clean = p.trim().replace(/^\.?\//, '').replace(/\\/g, '/');
    if (!root || !clean || clean.split('/').includes('..') || path.isAbsolute(clean)) { return undefined; }
    return vscode.Uri.joinPath(root.uri, ...clean.split('/'));
}

const DOC_LANGUAGES = new Set(['markdown', 'plaintext', 'json', 'jsonc', 'restructuredtext', 'log', 'ignore', 'properties', 'csv']);
const EXT_LANGUAGE: Record<string, string> = {
    py: 'python', ts: 'typescript', tsx: 'typescriptreact', js: 'javascript', jsx: 'javascriptreact', rs: 'rust',
    go: 'go', java: 'java', rb: 'ruby', c: 'c', h: 'c', cpp: 'cpp', hpp: 'cpp', cs: 'csharp',
};

/** Path and the rest of the repository, for a request or prime about this document. When the open file is not
 *  code (a README, notes), the code is written in the repository's main language, in the files it opens. */
async function repoContext(document: vscode.TextDocument): Promise<{ path?: string; files: RepoFile[]; language?: string }> {
    const inRepo = !!vscode.workspace.getWorkspaceFolder(document.uri);
    const files = inRepo ? await repoFiles(document.uri) : [];
    const out: { path?: string; files: RepoFile[]; language?: string } = { path: inRepo ? relPath(document.uri) : undefined, files };
    if (DOC_LANGUAGES.has(document.languageId)) {
        const counts = new Map<string, number>();
        for (const f of files) {
            const lang = EXT_LANGUAGE[f.path.split('.').pop() ?? ''];
            if (lang) { counts.set(lang, (counts.get(lang) ?? 0) + 1); }
        }
        const main = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
        if (main) { out.language = main[0]; }
    }
    return out;
}

function cursorHint(document: vscode.TextDocument, pos: vscode.Position, start: number): string {
    const from = Math.max(start, pos.line - 3);
    const before = document.getText(new vscode.Range(from, 0, pos.line, pos.character));
    const rest = document.lineAt(pos.line).text.slice(pos.character);
    return `line ${pos.line - start + 1} of the file shown, right after:\n\`\`\`\n${before}\n\`\`\`` +
        (rest.trim() ? `\n(the rest of that line, after the cursor, is: ${rest.trim()})` : '');
}

/** The demo always starts at the end of the file, so its whole prompt is known in advance and pre-baked. */
function demoPrompt(document: vscode.TextDocument) {
    const end = document.lineAt(document.lineCount - 1).range.end;
    const { text, start } = fileContext(document, end.line);
    return { text, start, cursor: cursorHint(document, end, start), request: cfg().get<string>('demoRequest', '') };
}

function schedulePrime(delayMs = 1500) {
    if (primeTimer) { clearTimeout(primeTimer); }
    primeTimer = setTimeout(async () => {
        const editor = codeEditor();
        if (!editor || generating) { return; }
        if (!ensureOrchestrator(true)) { return; }
        const language = editor.document.languageId;
        const repo = await repoContext(editor.document);
        if (generating) { return; }
        // With the demo panel open, pre-bake the whole demo request; otherwise just the file.
        const msg = panel
            ? (() => { const d = demoPrompt(editor.document); return { context: d.text, request: d.request, cursor: d.cursor }; })()
            : { context: fileContext(editor.document, editor.selection.active.line).text };
        const key = JSON.stringify([language, msg, repo]);
        if (key === lastPrimed) { return; }
        lastPrimed = key;
        send({ type: 'prime', language, ...msg, ...repo });
    }, delayMs);
}

// ── Commands ─────────────────────────────────────────────────────────────────

async function writeCode() {
    const editor = codeEditor();
    if (!editor || !ensureOrchestrator()) { return; }
    await useLf(editor);
    schedulePrime(0);   // usually a no-op: the file is already prefilled
    const cursor = editor.selection.active;
    const { text, start } = fileContext(editor.document, cursor.line);
    const hint = cursorHint(editor.document, cursor, start);
    const request = await vscode.window.showInputBox({
        prompt: 'What should I write?',
        placeHolder: 'e.g. an LRU cache with O(1) get and put',
    });
    if (!request) { return; }
    snapshot(editor.document);
    caption(request, 'task');
    begin(editor, editor.document.offsetAt(cursor), { type: 'request', text: request, context: text,
        language: editor.document.languageId, cursor: hint, ...(await repoContext(editor.document)) });
}

/** Play button (the pre-baked demo request), or a typed request: either way, write at the end of the file. */
async function startDemo(request?: string) {
    const editor = codeEditor();
    if (!editor) { vscode.window.showWarningMessage('DuckyCode: open the demo file first.'); return; }
    if (!ensureOrchestrator()) { return; }
    if (!DOC_LANGUAGES.has(editor.document.languageId)) { await useLf(editor); }
    const d = demoPrompt(editor.document);
    const text = request ?? d.request;
    if (!text) { vscode.window.showWarningMessage('DuckyCode: set duckyCode.demoRequest.'); return; }
    snapshot(editor.document);
    caption(text, 'task');
    begin(editor, editor.document.getText().length, { type: 'request', text, context: d.text,
        language: editor.document.languageId, cursor: d.cursor, ...(await repoContext(editor.document)) });
}

/** The panel's text box: the typed equivalent of talking to it. */
async function sayText(raw: string) {
    const text = raw.trim();
    if (!text) { return; }
    if (awaitingCheckIn !== undefined) {    // step mode asked "does that make sense?"
        if (isGoAhead(text)) {
            caption(text, 'user');
            continueRun();
            return;
        }
        awaitingCheckIn = undefined;        // a question or a change: interrupt at this clean point
        postPanel({ type: 'checkin', on: false });
    }
    if (generating && accepting) {          // it is writing: interrupt, then use this as the change
        await interrupt('mic');
        redirect(text);
    } else if (awaitingRedirect) {          // already interrupted and waiting for the change
        redirect(text);
    } else if (generating) {                // still starting up or thinking: nothing to change yet
        caption('still getting ready, try again in a moment', 'status');
    } else if (doc) {                       // a run has finished: continue from where it ended
        send({ type: 'interrupt', applied });
        redirect(text);
    } else {                                // nothing yet: this is the request
        await startDemo(text);
    }
}

function begin(editor: vscode.TextEditor, at: number, request: object, mode: 'write' | 'explain' = 'write') {
    doc = editor.document;
    offset = lineStart = narrateStart = at;
    rep = undefined;
    returnTo = undefined;
    accepting = false;
    awaitingCheckIn = undefined;
    explaining = mode === 'explain';
    setGenerating(true);
    setStatus('$(loading~spin) DuckyCode: thinking…');
    caption('thinking…', 'status');
    send({ ...request, mode, manual: manualMode });
}

// ── Explain mode, step mode, accepting edits, clearing ───────────────────────

/** Walk through the selected code (or the whole file) without changing it. */
async function explainCode() {
    const editor = codeEditor();
    if (!editor) { vscode.window.showWarningMessage('DuckyCode: open a file first.'); return; }
    if (!ensureOrchestrator()) { return; }
    if (generating) { await stopAll(); }
    const sel = editor.selection;
    const d = editor.document;
    const repo = await repoContext(d);
    const tour = sel.isEmpty && repo.files.length > 0;
    const request = tour
        ? 'Walk me through this codebase: what it is for, then each file that matters, opening it as you go, in the ' +
          'order a request flows through the code (entry point first). Show the key part of each file and explain ' +
          'how the pieces fit together.'
        : sel.isEmpty
        ? 'Walk me through this file.'
        : `Explain the part I highlighted (lines ${sel.start.line + 1} to ${sel.end.line + 1}; show it, and open other files where it helps to follow the code):\n\`\`\`\n${d.getText(sel)}\n\`\`\``;
    const { text, start } = fileContext(d, sel.active.line);
    caption(tour ? 'Explain this codebase' : sel.isEmpty ? 'Explain this file' : `Explain lines ${sel.start.line + 1} to ${sel.end.line + 1}`, 'task');
    begin(editor, d.offsetAt(sel.active), { type: 'request', text: request, context: text, language: d.languageId, ...repo,
        cursor: cursorHint(d, sel.active, start) }, 'explain');
}

/** Present an overnight run's result as a paced, narrated walkthrough, like a live session. */
async function reviewOvernight() {
    const editor = codeEditor();
    if (!editor) { vscode.window.showWarningMessage('DuckyCode: open a file of the repository first.'); return; }
    if (!ensureOrchestrator()) { return; }
    const dir = await vscode.window.showInputBox({
        prompt: 'Folder of the overnight run (its --out folder, on the machine running DuckyCode)',
        value: cfg().get<string>('overnightDir', 'duckycode-overnight'),
    });
    if (!dir) { return; }
    if (generating) { await stopAll(); }
    await useLf(editor);
    snapshot(editor.document);
    caption('Review the overnight work', 'task');
    begin(editor, editor.document.getText().length, { type: 'replay', dir });
}

function setManual(on: boolean) {
    manualMode = on;
    void memento?.update('duckyCode.manual', on);
    send({ type: 'set_mode', manual: on });
    postPanel({ type: 'mode', manual: on });
    // Switching to auto while a check-in is waiting: carry on.
    if (!on && awaitingCheckIn !== undefined) { continueRun(); }
}

/** Answer "yes, go on" to a check-in. */
function continueRun() {
    if (awaitingCheckIn === undefined) { return; }
    send({ type: 'continue', id: awaitingCheckIn });
    awaitingCheckIn = undefined;
    postPanel({ type: 'checkin', on: false });
    caption('', 'status');
    setUi('thinking');
}

/** Clear button: forget the conversation and start fresh; the code is not touched. */
async function clearConversation() {
    await stopAll();
    await undoEdits(true);   // the eraser also puts the code back the way it was
    send({ type: 'clear' });
    doc = undefined;
    applied = 0;
    awaitingRedirect = false;
    awaitingCheckIn = undefined;
    clearDecorations();
    postPanel({ type: 'clear' });
    lastPrimed = '';
    schedulePrime(0);
    setUi('idle');
    caption('cleared', 'status');
}

/** Lines of `after` that are new or changed compared with `before` (longest common subsequence). */
function changedLines(before: string, after: string): number[] {
    const a = before.split('\n');
    const b = after.split('\n');
    if (a.length * b.length > 4_000_000) { return []; }   // too big to diff here; skip the highlight
    const lcs: number[][] = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
    for (let i = a.length - 1; i >= 0; i--) {
        for (let j = b.length - 1; j >= 0; j--) {
            lcs[i][j] = a[i] === b[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
        }
    }
    const changed: number[] = [];
    let i = 0;
    let j = 0;
    while (j < b.length) {
        if (i < a.length && a[i] === b[j]) { i++; j++; }
        else if (i < a.length && lcs[i + 1][j] >= lcs[i][j + 1]) { i++; }
        else { changed.push(j); j++; }
    }
    return changed;
}

/** Every file DuckyCode changed since its snapshot: [document, changed line numbers]. */
/** Every file DuckyCode changed since its original, open or not (closed ones are opened, not shown). */
async function changedFiles(): Promise<Array<[vscode.TextDocument, number[]]>> {
    const out: Array<[vscode.TextDocument, number[]]> = [];
    for (const [key, original] of snapshots) {
        let d = vscode.workspace.textDocuments.find(t => t.uri.toString() === key);
        if (!d) {
            try { d = await vscode.workspace.openTextDocument(vscode.Uri.parse(key)); } catch { continue; }   // gone
        }
        const now = d.getText().replace(/\r\n/g, '\n');
        if (original.replace(/\r\n/g, '\n') !== now) { out.push([d, changedLines(original.replace(/\r\n/g, '\n'), now)]); }
    }
    return out;
}

/** After a run: mark what changed in every file DuckyCode touched, and offer Keep / Undo. */
async function updatePending() {
    const changed = await changedFiles();
    for (const e of vscode.window.visibleTextEditors) {
        const hit = changed.find(([d]) => d === e.document);
        e.setDecorations(pendingAdded, hit ? hit[1].map(l => new vscode.Range(l, 0, l, 0)) : []);
    }
    const lines = changed.reduce((n, [, l]) => n + l.length, 0);
    const files = changed.length;
    postPanel({ type: 'pending', on: files > 0, lines, files });
}

/** Keep: the current code becomes the new baseline (every file). */
async function acceptEdits() {
    for (const [d] of await changedFiles()) { snapshots.set(d.uri.toString(), d.getText()); }
    created.clear();
    saveBaseline();
    await updatePending();
    caption('changes kept', 'status');
}

/** Undo: put the file back the way it was before DuckyCode's changes, and pre-bake the demo again. */
async function undoEdits(quiet = false) {
    if (!quiet) { await stopAll(); }
    const changed = await changedFiles();
    if (!changed.length && !created.size) { return; }
    const wasCreated = new Set(created);
    const we = new vscode.WorkspaceEdit();
    for (const [d] of changed) {
        if (created.has(d.uri.toString())) { continue; }
        we.replace(d.uri, new vscode.Range(d.positionAt(0), d.positionAt(d.getText().length)), snapshots.get(d.uri.toString())!);
    }
    for (const c of created) {
        we.deleteFile(vscode.Uri.parse(c), { ignoreIfNotExists: true });
        snapshots.delete(c);
    }
    created.clear();
    await vscode.workspace.applyEdit(we);   // not generating any more, so this is not taken as an interjection
    // Save the restored files, so the originals are also what is on disk (and what a reload shows).
    for (const [d] of changed) {
        if (wasCreated.has(d.uri.toString())) { continue; }   // deleted: saving would bring it back
        if (!d.isClosed && d.isDirty) { try { await d.save(); } catch { /* read-only: leave it unsaved */ } }
    }
    saveBaseline();
    rep = undefined;
    returnTo = undefined;
    clearDecorations();
    await updatePending();
    lastPrimed = '';
    schedulePrime(0);
    setUi('idle');
    if (!quiet) { caption('changes undone', 'status'); }
}

/** Explain mode: highlight the part that starts with `target` (its whole indented block) and bring it into view. */
const created = new Set<string>();   // files DuckyCode created (Undo deletes them)

/** DuckyCode's offsets count a line break as one character. In a file with Windows line endings (\r\n), VS Code
 *  turns each typed \n into two characters, so typing would drift one character per line: switch the file to \n
 *  first (Undo still restores the original text). */
async function useLf(editor: vscode.TextEditor) {
    if (editor.document.eol !== vscode.EndOfLine.CRLF) { return; }
    const watched = generating && editor.document === doc;
    if (watched) { echoes++; }
    const ok = await editor.edit(eb => eb.setEndOfLine(vscode.EndOfLine.LF));
    if (watched && !ok) { echoes--; }
    log.appendLine(`switched ${relPath(editor.document.uri)} to LF line endings for typing (${ok ? 'ok' : 'failed'})`);
}

/** `@@ open <path>`: bring that file up (creating it if needed); typing, edits and shows continue there. */
async function openFile(p: string) {
    const uri = resolveRepoPath(p);
    if (!uri) { log.appendLine(`open: ignoring path outside the workspace: ${p}`); return; }
    let exists = true;
    try { await vscode.workspace.fs.stat(uri); } catch { exists = false; }
    if (!exists && !explaining) {
        const we = new vscode.WorkspaceEdit();
        we.createFile(uri, { ignoreIfExists: true });
        await vscode.workspace.applyEdit(we);
        created.add(uri.toString());
        snapshots.set(uri.toString(), '');
        saveBaseline();
    } else if (!exists) {
        log.appendLine(`open: ${p} does not exist`);
        return;
    }
    const d = await vscode.workspace.openTextDocument(uri);
    if (!explaining) { snapshot(d); }
    clearDecorations();
    const column = lastEditor?.viewColumn ?? vscode.ViewColumn.One;
    const ed = await vscode.window.showTextDocument(d, { viewColumn: column, preserveFocus: false, preview: false });
    if (!explaining) { await useLf(ed); }
    lastEditor = ed;
    doc = d;
    rep = undefined;
    returnTo = undefined;
    offset = lineStart = narrateStart = d.getText().length;
    if (offset > 0 && !d.getText().endsWith('\n') && !explaining) {
        await insertText('\n');
        lineStart = narrateStart = offset;
    }
    caption(`→ ${relPath(uri)}`, 'status');
}

function showPart(target: string) {
    const ed = (doc && vscode.window.visibleTextEditors.find(e => e.document === doc)) ?? codeEditor();
    if (!ed) { return; }
    const want = target.trim();
    const lines = ed.document.getText().split('\n');
    let idx = lines.findIndex(l => l.trim() === want);
    if (idx < 0 && want.length >= 4) { idx = lines.findIndex(l => l.trim().startsWith(want) || (l.trim().length >= 4 && want.startsWith(l.trim()))); }
    if (idx < 0) { log.appendLine(`show: line not found: ${target}`); return; }
    const indent = lines[idx].length - lines[idx].trimStart().length;
    let end = idx;
    if (/[:{]\s*$/.test(lines[idx])) {   // a block: extend to its last indented line
        let j = idx + 1;
        while (j < lines.length && (!lines[j].trim() || lines[j].length - lines[j].trimStart().length > indent)) {
            if (lines[j].trim()) { end = j; }
            j++;
        }
        if (j < lines.length && /^\s*[}\])]/.test(lines[j])) { end = j; }
    }
    const range = new vscode.Range(idx, 0, end, lines[end].length);
    ed.setDecorations(shown, [range]);
    ed.revealRange(range, vscode.TextEditorRevealType.InCenterIfOutsideViewport);
}

/** Stop typing at a clean point. Returns false if there was nothing to interrupt. */
/** Stop button: always stops. While typing, stop cleanly at the last complete line; while still thinking or
 *  starting up, shut the orchestrator down so the next Start begins fresh (and re-reads ~/.duckycode). */
async function stopAll() {
    if (recording) {
        recording = false;
        try { await audio('stopRecording'); } catch { /* nothing to save */ }
    }
    audio('stopSpeaking').catch(() => undefined);
    if (generating && accepting) {
        accepting = false;
        await chain;
        await rollbackPartial();
        send({ type: 'interrupt', applied });
        finish('$(debug-stop) DuckyCode: stopped');
    } else if (generating) {
        stopOrchestrator();
    } else {
        setUi('idle');
    }
    caption('stopped', 'status');
}

/** Remove the half-typed line, or put back the original lines of a half-done replace. */
async function rollbackPartial() {
    if (doc && rep) {
        // Half-done replace: put the original lines back.
        const remaining = rep.gliding ? rep.old.join('').length : 0;
        const r = rep;
        await applyEdit(we => we.replace(doc!.uri, range(r.start, offset + remaining), r.original));
        shiftReturn(r.start, r.original.length - (offset + remaining - r.start));
        offset = lineStart = r.start;
        rep = undefined;
    } else if (doc && offset > lineStart) {
        await applyEdit(we => we.delete(doc!.uri, range(lineStart, offset)));
        shiftReturn(lineStart, -(offset - lineStart));
        offset = lineStart;
    }
    if (returnTo !== undefined) {   // interrupted while up at the imports: continue back at the main spot
        offset = lineStart = returnTo;
        returnTo = undefined;
    }
}

async function interrupt(why: 'typed' | 'mic' | 'edit'): Promise<boolean> {
    if (!generating || !accepting) { return false; }
    accepting = false;
    awaitingCheckIn = undefined;
    postPanel({ type: 'checkin', on: false });
    await chain;
    audio('stopSpeaking').catch(() => undefined);
    postPanel({ type: 'endstream' });
    await rollbackPartial();
    send({ type: 'interrupt', applied });
    awaitingRedirect = true;
    clearDecorations();
    setStatus('$(debug-pause) DuckyCode: listening…');
    if (why !== 'mic') {
        const feedback = await vscode.window.showInputBox({ prompt: 'What should I change? (Win+H to dictate)' });
        if (feedback) { redirect(feedback); } else { finish('$(comment-discussion) DuckyCode'); }
    }
    return true;
}

function redirect(text: string) {
    awaitingRedirect = false;
    caption(text, 'user');
    setGenerating(true);
    setStatus('$(loading~spin) DuckyCode: adjusting…');
    send({ type: 'redirect', text });
}

/** Mic button: turns hands-free listening on or off. While on, whatever the user says is transcribed and handled
 *  like typed text: it interrupts the writing at a clean point, answers a check-in, or starts a request.
 *  (DuckyCode's own voice is ignored, so talk while it is typing or between its sentences.) */
let handsFree = false;
const heardOverlap: boolean[] = [];   // per hands-free phrase in flight: DuckyCode was talking at the time
const recentSpeech: Array<{ text: string; at: number }> = [];   // what DuckyCode said lately (to ignore its echo)

function words(t: string): string[] {
    return t.toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);
}

/** What the user said once DuckyCode's own recent words (picked up by the mic from the speakers) are removed:
 *  runs of three or more words that it just said, in the same order, are its echo. */
function withoutEcho(text: string): string {
    const spoken = recentSpeech.filter(s => Date.now() - s.at < 30_000).map(s => words(s.text));
    const heard = text.split(/\s+/).filter(Boolean);
    const norm = heard.map(w => words(w)[0] ?? '');
    const echo = new Array(heard.length).fill(false);
    for (let i = 0; i < norm.length; i++) {
        let best = 0;
        for (const sp of spoken) {
            for (let j = 0; j < sp.length; j++) {
                let k = 0;
                while (i + k < norm.length && j + k < sp.length && norm[i + k] === sp[j + k]) { k++; }
                best = Math.max(best, k);
            }
        }
        if (best >= 3) { for (let k = 0; k < best; k++) { echo[i + k] = true; } }
    }
    const kept = heard.filter((_, i) => !echo[i]);
    return kept.join(' ').replace(/^[\s,.]+/, '');
}

async function toggleMic() {
    // Press-to-talk is the default (the recorder that is known to work); hands-free listening is opt-in.
    if (!handsFree && !cfg().get<boolean>('handsFree', false)) { return pushToTalk(); }
    if (handsFree) {
        handsFree = false;
        postPanel({ type: 'handsfree', on: false });
        audio('stopListening').catch(() => undefined);
        caption('mic off', 'status');
        return;
    }
    try {
        await audio('startListening');
    } catch (e) {
        const why = e instanceof Error ? e.message : String(e);
        log.appendLine(`hands-free listening unavailable (${why}); using press-to-talk instead`);
        // Older audio extension, or Windows speech recognition unavailable: press to talk, press again to send.
        return pushToTalk();
    }
    handsFree = true;
    postPanel({ type: 'handsfree', on: true });
    caption('listening: just talk', 'status');
    void (async () => {
        while (handsFree) {
            let wav = '';
            try { wav = await audio<string>('nextUtterance'); } catch (e) { log.appendLine(`listening failed: ${e}`); break; }
            if (!handsFree) { break; }
            if (wav) {
                let audio64 = wav;
                let overlap = false;
                try { const u = JSON.parse(wav); audio64 = u.wav; overlap = !!u.overlap; } catch { /* older audio extension: plain base64 */ }
                log.appendLine(`hands-free: heard a phrase${overlap ? ' (while speaking)' : ''}, transcribing`);
                if (!overlap) { caption('heard you, transcribing…', 'status'); }
                heardOverlap.push(overlap);
                send({ type: 'interject', audio_wav_b64: audio64 });   // the answer comes back as a transcript
            }
        }
        if (handsFree) { handsFree = false; postPanel({ type: 'handsfree', on: false }); }
    })();
}

/** Push-to-talk (kept for a keyboard shortcut): first press interrupts and records, second press sends it. */
async function pushToTalk() {
    if (!recording) {
        // At a check-in the answer may be "yes, go on", so listen first and decide afterwards (see sayText).
        if (awaitingCheckIn === undefined && !(await interrupt('mic'))) {
            if (!doc) { caption('press play to start first', 'status'); return; }
            send({ type: 'interrupt', applied });       // a finished run: continue from where it ended
            awaitingRedirect = true;
        }
        try {
            await audio('startRecording');
            recording = true;
            setUi('listening');
            caption('listening… tap the mic again when you are done', 'status');
        } catch (e) {
            const why = e instanceof Error ? e.message : String(e);
            log.appendLine(`mic unavailable: ${why}`);
            vscode.window.showWarningMessage(`DuckyCode: microphone unavailable. ${why}`);
            caption('mic unavailable: type your change in the box instead', 'status');
            setUi('idle');
        }
        return;
    }
    recording = false;
    setUi('thinking');
    caption('transcribing…', 'status');
    try {
        const wav = await audio<string>('stopRecording');
        send({ type: 'interject', audio_wav_b64: wav });   // the orchestrator answers with a transcript
    } catch (e) {
        // Usually a silent recording (Windows blocking the mic). Stay paused so the change can be typed instead.
        vscode.window.showWarningMessage(`DuckyCode: ${e instanceof Error ? e.message : e}`);
        caption("didn't hear anything: type your change in the box instead", 'status');
        setUi('idle');
    }
}

function stopOrchestrator() {
    orch?.kill();
    orch = undefined;
    finish('$(comment-discussion) DuckyCode: stopped');
}

// ── Editor edits ─────────────────────────────────────────────────────────────

function range(a: number, b: number): vscode.Range {
    return new vscode.Range(doc!.positionAt(a), doc!.positionAt(b));
}

function onEdit(e: vscode.TextDocumentChangeEvent) {
    if (!generating || e.document !== doc || e.contentChanges.length === 0) { return; }
    if (echoes > 0) { echoes--; return; }
    for (const c of e.contentChanges) {
        const delta = c.text.length - c.rangeLength;
        if (c.rangeOffset < offset) { offset += delta; }
        if (c.rangeOffset < lineStart) { lineStart += delta; }
        if (c.rangeOffset < narrateStart) { narrateStart += delta; }
        if (rep && c.rangeOffset < rep.start) { rep.start += delta; }
        if (returnTo !== undefined && c.rangeOffset < returnTo) { returnTo += delta; }
    }
    void interrupt('edit');   // the user typing in the file means "stop"
}

async function applyEdit(build: (we: vscode.WorkspaceEdit) => void): Promise<boolean> {
    const we = new vscode.WorkspaceEdit();
    build(we);
    echoes++;
    const ok = await vscode.workspace.applyEdit(we);
    if (!ok) { echoes--; }
    return ok;
}

/** Keep `returnTo` pointing at the same text when something is inserted (delta > 0) or deleted before it. */
function shiftReturn(at: number, delta: number) {
    if (returnTo !== undefined && at <= returnTo) { returnTo = Math.max(at, returnTo + delta); }
}

async function insertText(text: string) {
    if (!doc || !text) { return; }
    const at = doc.positionAt(offset);
    if (!(await applyEdit(we => we.insert(doc!.uri, at, text)))) { return; }
    shiftReturn(offset, text.length);
    offset += text.length;
    const nl = text.lastIndexOf('\n');
    if (nl >= 0) { lineStart = offset - (text.length - nl - 1); }
}

async function deleteRemainingOld() {
    if (!rep || rep.old.length === 0) { return; }
    const n = rep.old.join('').length;
    rep.old = [];
    await applyEdit(we => we.delete(doc!.uri, range(offset, offset + n)));
    shiftReturn(offset, -n);
}

async function token(text: string) {
    if (!accepting || !doc) { return; }
    if (applied === 0 && !rep) { await openLine(); }   // starting mid-line: type on a fresh line
    applied++;
    lastTokenAt = Date.now();
    if (uiState === 'thinking') { setUi('typing'); }
    if (!rep || !rep.gliding) {
        await insertText(text);
    } else {
        for (const ch of text) {
            if (!rep.gliding) { await insertText(ch); continue; }
            rep.held += ch;
            const old = rep.old[0] ?? '';
            if (old.startsWith(rep.held)) {
                if (rep.held === old) {   // an unchanged line: glide past it instead of retyping
                    offset += old.length;
                    lineStart = offset;
                    rep.old.shift();
                    rep.held = '';
                }
                continue;
            }
            const held = rep.held;
            rep.held = '';
            rep.gliding = false;
            await deleteRemainingOld();
            await insertText(held);
        }
    }
    decorate();
}

function lineOffsets(): { offs: number[]; lines: string[] } {
    const text = doc!.getText();
    const lines = text.match(/[^\n]*\n|[^\n]+$/g) ?? [];
    const offs: number[] = [];
    let pos = 0;
    for (const l of lines) { offs.push(pos); pos += l.length; }
    return { offs, lines };
}

/** Move the typing position for "@@ insert <at>": end, imports, before <name>, after <name>. */
async function moveTo(at: string) {
    if (!doc) { return; }
    const words = at.trim().split(/\s+/);
    const { offs, lines } = lineOffsets();
    const text = doc.getText();
    if (words[0] === 'back') {   // done with the imports: return to where typing was
        if (returnTo !== undefined) { offset = returnTo; }
        returnTo = undefined;
        await openLine();
        lineStart = narrateStart = offset;
        decorate();
        return;
    }
    returnTo = words[0] === 'imports' ? offset : undefined;
    if (words[0] === 'imports') {
        let last = -1;
        lines.slice(0, 80).forEach((l, i) => {
            if (/^(import |from \S+ import |const .*= require\(|use |#include )/.test(l)) { last = i; }
        });
        offset = last >= 0 ? offs[last] + lines[last].length : 0;
    } else if ((words[0] === 'before' || words[0] === 'after') && words[1]) {
        const name = words[1].split('(')[0].split('.').pop()!;
        const esc = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const pat = new RegExp(`^(\\s*)(export\\s+)?(async\\s+)?(def|class|function|fn|func|pub fn|struct|impl)\\s+${esc}\\b`);
        let idx = lines.findIndex(l => pat.test(l));
        if (idx < 0) {
            log.appendLine(`insert target not found: ${at}; using end of file`);
            return moveTo('end');
        }
        if (words[0] === 'before') {
            while (idx > 0 && lines[idx - 1].trimStart().startsWith('@')) { idx--; }
            offset = offs[idx];
        } else {
            const indent = lines[idx].length - lines[idx].trimStart().length;
            let j = idx + 1;
            while (j < lines.length && (!lines[j].trim() || lines[j].length - lines[j].trimStart().length > indent
                || /^\s*[}\])]/.test(lines[j]))) { j++; }
            offset = j < lines.length ? offs[j] : text.length;
        }
    } else {   // "end", or anything unknown
        if (text.length && !text.endsWith('\n')) {
            offset = text.length;
            await insertText('\n');
        }
        offset = doc.getText().length;
    }
    await openLine();
    lineStart = narrateStart = offset;
    decorate();
}

/** Like pressing Enter before typing: if there is existing text to the right of the typing position, put it on its
 *  own line first, so new code is typed on a fresh line instead of pushing that text along. */
async function openLine() {
    if (!doc) { return; }
    const text = doc.getText();
    if (offset >= text.length || text[offset] === '\n') { return; }
    const at = offset;
    if (await applyEdit(we => we.insert(doc!.uri, doc!.positionAt(at), '\n'))) {
        shiftReturn(at, 1);   // the typing position stays just before the new line break
    }
}

/** Start "@@ replace": find the old lines (exact, then ignoring indentation) and strike them through. */
function beginReplace(search: string) {
    if (!doc) { return; }
    const want = search.split('\n').map(l => l.trimEnd());
    while (want.length && !want[0]) { want.shift(); }
    while (want.length && !want[want.length - 1]) { want.pop(); }
    const { offs, lines } = lineOffsets();
    for (const norm of [(s: string) => s.trimEnd(), (s: string) => s.trim()]) {
        const w = want.map(norm);
        for (let i = 0; i + w.length <= lines.length; i++) {
            if (w.every((x, k) => norm(lines[i + k].replace(/\n$/, '')) === x)) {
                const old = lines.slice(i, i + w.length);
                rep = { start: offs[i], original: old.join(''), old, held: '', gliding: true };
                offset = lineStart = narrateStart = offs[i];
                decorate();
                return;
            }
        }
    }
    log.appendLine(`replace target not found:\n${search}`);
    rep = { start: offset, original: '', old: [], held: '', gliding: false };   // fall back to plain typing
}

async function endReplace() {
    if (rep?.gliding) {
        const held = rep.held;
        await deleteRemainingOld();
        await insertText(held);
    }
    rep = undefined;
    decorate();
}

function decorate() {
    if (!doc) { return; }
    const here = doc.positionAt(offset);
    for (const ed of vscode.window.visibleTextEditors) {
        if (ed.document !== doc) { continue; }
        ed.setDecorations(ghost, [new vscode.Range(here, here)]);
        ed.setDecorations(narrated, [new vscode.Range(doc.positionAt(Math.min(narrateStart, offset)), here)]);
        ed.setDecorations(removing, rep && rep.old.length ? [range(offset, offset + rep.old.join('').length)] : []);
        ed.revealRange(new vscode.Range(here, here), vscode.TextEditorRevealType.InCenterIfOutsideViewport);
    }
}

function clearDecorations() {
    for (const ed of vscode.window.visibleTextEditors) {
        ed.setDecorations(ghost, []);
        ed.setDecorations(narrated, []);
        ed.setDecorations(removing, []);
        ed.setDecorations(shown, []);
    }
}

// ── Audio (the laptop-side "DuckyCode Audio" extension, if installed) ─────

// The audio extension may start after this one, so a "no" is never cached: ask again until it answers.
let audioFound = false;
let warnedNoAudio = false;
const AUDIO_MISSING = 'The DuckyCode Audio extension is not installed on this machine, so there is no voice or mic. ' +
    'Install duckycode-audio-*.vsix (Extensions > ... > Install from VSIX) in a local VS Code window.';

async function hasAudio(): Promise<boolean> {
    if (!audioFound) {
        try {
            audioFound = (await vscode.commands.executeCommand('duckyAudio.ping')) === 'ok';
        } catch {
            audioFound = false;
        }
    }
    return audioFound;
}

async function audio<T = void>(cmd: 'speak' | 'playWav' | 'stopSpeaking' | 'startRecording' | 'stopRecording' | 'startListening' | 'nextUtterance' | 'stopListening', ...args: unknown[]): Promise<T> {
    if (!(await hasAudio())) { throw new Error(AUDIO_MISSING); }
    return vscode.commands.executeCommand<T>(`duckyAudio.${cmd}`, ...args);
}

/** Play the neural voice's audio for this line (or fall back to the system voice), then ack it. */
async function speak(id: number, text: string, wav?: string) {
    setUi('speaking');
    try {
        if (wav) { await audio('playWav', wav); } else { await audio('speak', text); }
    } catch (e) {
        log.appendLine(`speech failed: ${e}`);
        if (!warnedNoAudio && !(await hasAudio())) {
            warnedNoAudio = true;
            vscode.window.showWarningMessage(`DuckyCode: ${AUDIO_MISSING}`);
        }
        // Keep the natural pause even without sound, so the pacing stays the same.
        await new Promise(r => setTimeout(r, 300 + text.split(/\s+/).length * 400));
    }
    send({ type: 'spoken', id });
    if (uiState === 'speaking') { setUi(generating ? 'typing' : 'idle'); }
    lastTokenAt = Date.now();
}

// ── Orchestrator process ─────────────────────────────────────────────────────

function ensureOrchestrator(quiet = false): boolean {
    if (orch && orch.exitCode === null) { return true; }
    const c = cfg();
    const remoteHost = c.get<string>('remoteHost', '').trim();
    if (remoteHost && !/^[A-Za-z0-9_][A-Za-z0-9._@-]*$/.test(remoteHost)) {
        if (!quiet) { vscode.window.showErrorMessage(`DuckyCode: "${remoteHost}" is not a valid SSH host name.`); }
        return false;
    }
    const bin = remoteHost ? c.get<string>('remoteCommand', '') : (c.get<string>('orchestratorPath') || bundledBinary());
    if (!bin) {
        if (!quiet) { vscode.window.showErrorMessage('DuckyCode: set duckyCode.remoteHost (or duckyCode.orchestratorPath).'); }
        return false;
    }
    void hasAudio().then(present => startOrchestrator(bin, remoteHost, present));
    return true;
}

/** Quote for a POSIX shell (the remote side of `ssh host command`). */
function shq(s: string): string {
    return `'${s.replace(/'/g, `'\\''`)}'`;
}

function startOrchestrator(bin: string, remoteHost: string, audioPresent: boolean) {
    if (orch && orch.exitCode === null) { return; }
    const c = cfg();
    const vars: Record<string, string> = {
        // Empty: the orchestrator uses the address serve_demo.sh recorded in ~/.duckycode/server_url.
        LLAMA_SERVER_URL: c.get<string>('llamaServerUrl', ''),
        TYPING_CPS: String(c.get<number>('typingCps', 10)),
        // With the audio extension this machine speaks and acks each sentence; otherwise keep the pacing
        // but stay silent.
        // The editor always does the speaking (it decides at playback time whether there is audio), except
        // for a local orchestrator without the audio extension, which can use a voice of its own.
        TTS: audioPresent || remoteHost ? 'client' : c.get<string>('tts', 'none'),
        RUST_LOG: 'info',
    };
    const whisper = c.get<string>('whisperUrl');
    if (whisper) { vars.WHISPER_URL = whisper; }
    const stdio: cp.StdioOptions = ['pipe', 'pipe', 'pipe'];
    let child: cp.ChildProcess;
    if (remoteHost) {
        // Reach the orchestrator over the user's own ssh setup (~/.ssh/config, keys); the JSON-lines protocol
        // rides on the connection's stdin/stdout. `bin` is the user's remote shell command (by default an srun
        // into the server's job, so the orchestrator runs on the compute node). Editor, voice and mic stay here.
        const command = ['env', ...Object.entries(vars).map(([k, v]) => `${k}=${shq(v)}`), bin].join(' ');
        child = cp.spawn('ssh', ['-T', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=30', remoteHost, command],
            { stdio, windowsHide: true });
        log.appendLine(`starting orchestrator on ${remoteHost}: ${bin}`);
    } else {
        child = cp.spawn(bin, [], { env: { ...process.env, ...vars }, stdio });
    }
    orch = child;
    lastPrimed = '';   // a new orchestrator talks to a cache that has not seen this file
    readline.createInterface({ input: child.stdout! }).on('line', onMessage);
    child.stderr?.on('data', (d: Buffer) => log.append(d.toString()));
    child.on('error', err => vscode.window.showErrorMessage(`DuckyCode: cannot start orchestrator: ${err.message}`));
    child.on('exit', code => {
        log.appendLine(`orchestrator exited (code ${code})`);
        const userWaiting = generating;   // only pop up messages when the user actually asked for something
        if (remoteHost && code === 255) {
            vscode.window.showErrorMessage(`DuckyCode: could not ssh to "${remoteHost}". Check that "ssh ${remoteHost}" works without a password prompt.`);
        } else if ((code === 3 || code === 4) && lastStatus) {
            // The launcher explained why: the server job is still queued (3) or does not exist (4).
            if (userWaiting) { vscode.window.showWarningMessage(`DuckyCode: ${lastStatus}`); }
        } else if (remoteHost && code !== 0 && code !== null) {
            vscode.window.showErrorMessage('DuckyCode: the orchestrator stopped unexpectedly on the cluster (details in View > Output > DuckyCode).');
        }
        if (orch === child) {
            orch = undefined;
            postPanel({ type: 'busy', on: code === 3 });   // still queued: keep spinning
            const waiting = code === 3 ? '$(clock) DuckyCode: waiting for a GPU node' : '$(error) DuckyCode: not connected';
            finish(waiting);
            if (lastStatus && (code === 3 || code === 4)) { caption(lastStatus, 'status'); }
        }
    });
    for (const m of pending.splice(0)) { child.stdin?.write(m); }
}

function bundledBinary(): string | undefined {
    const exe = process.platform === 'win32' ? 'duckycode.exe' : 'duckycode';
    const bin = [
        path.join(__dirname, '..', 'bin', exe),
        path.join(__dirname, '..', '..', 'target', 'release', exe),
    ].find(p => fs.existsSync(p));
    // Installing a .vsix can drop the execute bit on bundled binaries.
    if (bin && process.platform !== 'win32') {
        try { fs.chmodSync(bin, 0o755); } catch { /* read-only install: spawn will report the problem */ }
    }
    return bin;
}

const pending: string[] = [];   // messages sent before the orchestrator process exists

function send(msg: object) {
    const line = JSON.stringify(msg) + '\n';
    if (orch?.stdin) { orch.stdin.write(line); } else { pending.push(line); }
}

function onMessage(line: string) {
    let msg: OrchMsg;
    try { msg = JSON.parse(line); } catch { return; }
    switch (msg.type) {
        case 'start':
            accepting = true;
            applied = 0;
            narrateStart = offset;
            break;
        case 'token': {
            const text = msg.text;
            if (accepting) { enqueue(() => token(text)); }
            break;
        }
        case 'narrate': {
            const m = msg;
            if (!accepting) { break; }
            // Speech waits for earlier edits so the voice lines up with the code it describes.
            enqueue(async () => {
                if (!accepting) { return; }
                narrateStart = offset;
                setStatus(`$(megaphone) ${m.text}`);
                caption(m.text, m.kind, m.speak ? speechMs(m.text, m.audio_wav_b64) : undefined);
                recentSpeech.push({ text: m.text, at: Date.now() });
                if (recentSpeech.length > 8) { recentSpeech.shift(); }
                decorate();
                if (m.speak) { void speak(m.id, m.text, m.audio_wav_b64); }
            });
            break;
        }
        case 'insert': {
            const at = msg.at;
            if (accepting) { enqueue(() => moveTo(at)); }
            break;
        }
        case 'replace': {
            const search = msg.search;
            if (accepting) { enqueue(async () => beginReplace(search)); }
            break;
        }
        case 'end_replace':
            if (accepting) { enqueue(endReplace); }
            break;
        case 'transcript': {
            // Spoken words go through the same path as typed ones (a check-in answer, a change, a question).
            const overlap = handsFree && heardOverlap.length ? heardOverlap.shift()! : false;
            const text = overlap ? withoutEcho(msg.text) : msg.text;
            log.appendLine(`transcript: "${msg.text}"${overlap ? ` -> without its own voice: "${text}"` : ''}`);
            if (overlap && !text.trim()) { break; }   // only its own voice
            if (text.trim()) {
                void sayText(text);
            } else {
                caption(handsFree ? 'listening: just talk' : "didn't catch that: try again, or type it in the box", 'status');
                setUi(awaitingCheckIn !== undefined ? 'asking' : 'idle');
            }
            break;
        }
        case 'open': {
            const p = msg.path;
            if (accepting) { enqueue(() => openFile(p)); }
            break;
        }
        case 'show': {
            const target = msg.target;
            if (accepting) { enqueue(async () => showPart(target)); }
            break;
        }
        case 'diagram':
            if (accepting) { postPanel({ type: 'diagram', source: msg.source }); }
            break;
        case 'check_in': {
            const id = msg.id;
            if (!accepting) { break; }
            enqueue(async () => {
                awaitingCheckIn = id;
                setUi('asking');
                postPanel({ type: 'checkin', on: true });
                caption('say or type "yes" to continue, or ask a question', 'status');
            });
            break;
        }
        case 'status':
            // Backend not ready yet (queued for a node, loading the model, warming up) or just became ready.
            lastStatus = msg.text;
            // Reading the code (prefill) is quick and jumps from 0 to 100%: show it as a spinning ring. Only slow,
            // steady waits (reading and loading the model's weights) get the filling progress ring.
            postPanel({ type: 'progress', value: msg.state === 'ready' || msg.state === 'prefilling' ? null : (msg.progress ?? null) });
            // Anything but ready (queued, loading, warming up, preparing): the mic ring spins.
            postPanel({ type: 'busy', on: msg.state !== 'ready' && msg.state !== 'nojob' });
            if (msg.state === 'ready') {
                setStatus('$(comment-discussion) DuckyCode: ready');
                caption(generating ? 'thinking…' : 'ready', 'status');
            } else {
                setStatus(`$(loading~spin) DuckyCode: ${msg.text}`);
                caption(msg.text, 'status');
            }
            break;
        case 'stats':
            modelTps = msg.model_tps;
            status.tooltip = `Model decode: ${modelTps.toFixed(2)} tok/s`;
            postPanel({ type: 'tps', value: modelTps });
            break;
        case 'done':
            if (accepting) {
                enqueue(async () => {
                    finish(`$(check) DuckyCode: this code ducks! (${modelTps.toFixed(1)} tok/s)`);
                    caption('This code ducks!', 'status');
                });
            }
            break;
        case 'error':
            vscode.window.showErrorMessage(`DuckyCode: ${msg.message}`);
            caption(msg.message, 'status');
            break;
    }
}

function enqueue(fn: () => Promise<unknown>) {
    chain = chain.then(fn).catch(err => log.appendLine(`edit failed: ${err}`));
}

function finish(text: string) {
    accepting = false;
    awaitingRedirect = false;
    awaitingCheckIn = undefined;
    postPanel({ type: 'checkin', on: false });
    rep = undefined;
    setGenerating(false);
    clearDecorations();
    setStatus(text);
    updatePending();   // offer Keep / Undo for whatever changed
}

function setGenerating(on: boolean) {
    generating = on;
    void vscode.commands.executeCommand('setContext', 'duckyCode.generating', on);
    setUi(on ? 'thinking' : 'idle');
}

function setStatus(text: string) {
    status.text = text;
}

// ── Demo panel ───────────────────────────────────────────────────────────────

/** `ms`: reveal the text word by word over this long (how long it takes to say it). */
function caption(text: string, kind: SpeechKind | 'user' | 'status' | 'task', ms?: number) {
    postPanel({ type: 'caption', text, kind, ms });
}

/** How long a spoken line lasts: the WAV's length, or the same estimate the silent fallback uses. */
function speechMs(text: string, wavB64?: string): number {
    if (wavB64) {
        try {
            const wav = Buffer.from(wavB64.slice(0, 200), 'base64');
            const byteRate = wav.readUInt32LE(28);
            const bytes = Math.floor(wavB64.length * 3 / 4) - 44;
            if (byteRate > 0) { return bytes / byteRate * 1000; }
        } catch { /* fall through to the estimate */ }
    }
    return 300 + text.split(/\s+/).length * 400;
}

function postPanel(msg: object) {
    void panel?.webview.postMessage(msg);
}

function openPanel(ctx: vscode.ExtensionContext) {
    if (panel) { panel.reveal(vscode.ViewColumn.Beside, true); return; }
    const media = vscode.Uri.joinPath(ctx.extensionUri, 'media');
    panel = vscode.window.createWebviewPanel('duckyCode', 'DuckyCode', { viewColumn: vscode.ViewColumn.Beside, preserveFocus: true },
        { enableScripts: true, retainContextWhenHidden: true, localResourceRoots: [media] });
    panel.webview.html = panelHtml(panel.webview, panel.webview.asWebviewUri(vscode.Uri.joinPath(media, 'mermaid.min.js')));
    panel.iconPath = vscode.Uri.joinPath(media, 'icon.png');
    panel.onDidDispose(() => { panel = undefined; }, undefined, ctx.subscriptions);
    panel.webview.onDidReceiveMessage((m: { cmd: string; text?: string; manual?: boolean }) => {
        switch (m.cmd) {
            case 'ready':
                setUi(uiState);
                postPanel({ type: 'mode', manual: manualMode });
                updatePending();
                return;
            case 'say': void sayText(m.text ?? ''); return;
            case 'mode': setManual(!!m.manual); return;
            case 'more': void sayText('Can you explain that part a bit more?'); return;
        }
        const cmd = ({
            mic: 'duckyCode.interject', play: 'duckyCode.togglePlay', clear: 'duckyCode.clear', explain: 'duckyCode.explain',
            yes: 'duckyCode.continue', keep: 'duckyCode.acceptEdits', undo: 'duckyCode.undoEdits',
        } as Record<string, string>)[m.cmd];
        if (cmd) { void vscode.commands.executeCommand(cmd); }
    });
    const ed = codeEditor();
    if (ed) { snapshot(ed.document); }   // what Undo goes back to
    lastPrimed = '';
    schedulePrime(0);   // pre-bake the demo request now that the panel is open
}

// Icons (24x24, drawn with currentColor) so the round buttons hold symbols only, no text or emoji.
const ICONS = {
    mic: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="2.5" width="6" height="12" rx="3"/><path d="M5 10.5a7 7 0 0 0 14 0"/><line x1="12" y1="17.5" x2="12" y2="21.5"/></svg>',
    play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M8.5 5.2v13.6a1 1 0 0 0 1.52.85l10.6-6.8a1 1 0 0 0 0-1.7l-10.6-6.8A1 1 0 0 0 8.5 5.2z"/></svg>',
    stop: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6.5" y="6.5" width="11" height="11" rx="2"/></svg>',
    clear: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m7 21-4.3-4.3a2.4 2.4 0 0 1 0-3.4l9.6-9.6a2.4 2.4 0 0 1 3.4 0l5.6 5.6a2.4 2.4 0 0 1 0 3.4L13 21"/><path d="M22 21H7"/><path d="m5 11 9 9"/></svg>',
    send: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>',
    bulb: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.3h6c0-1 .4-1.8 1-2.3A7 7 0 0 0 12 2z"/></svg>',
};

function panelHtml(webview: vscode.Webview, mermaidUri: vscode.Uri): string {
    const nonce = Math.random().toString(36).slice(2);
    const csp = `default-src 'none'; style-src 'unsafe-inline' ${webview.cspSource}; img-src ${webview.cspSource} data:; ` +
        `font-src ${webview.cspSource}; script-src 'nonce-${nonce}' ${webview.cspSource};`;
    return `<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="${csp}">
<style>
  :root {
    --accent: #ffc83d;            /* duck yellow */
    --accent-ink: #2b2100;
    --live: #e5484d;              /* recording */
    --muted: color-mix(in srgb, var(--vscode-foreground) 55%, transparent);
    --bubble: var(--vscode-editorWidget-background, rgba(127,127,127,.12));
    --edge: var(--vscode-widget-border, rgba(127,127,127,.25));
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body { font-family: var(--vscode-font-family); color: var(--vscode-foreground);
         background: var(--vscode-editor-background); display: flex; flex-direction: column; }
  header { padding: 12px 16px 0; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .brand { font-weight: 600; font-size: 14px; margin-right: auto; }
  .brand span { font-weight: 400; font-style: italic; color: var(--muted); margin-left: 6px; }
  .seg { display: inline-flex; border: 1px solid var(--edge); border-radius: 999px; overflow: hidden; }
  .seg button { border: none; background: transparent; color: var(--muted); font: inherit; font-size: 12px;
                padding: 5px 12px; cursor: pointer; }
  .seg button.on { background: var(--accent); color: var(--accent-ink); font-weight: 600; }
  .pill { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--edge); border-radius: 999px;
          background: var(--bubble); color: var(--vscode-foreground); font: inherit; font-size: 12px; padding: 5px 12px; cursor: pointer; }
  .pill:hover { border-color: var(--vscode-focusBorder); }
  .pill svg { width: 14px; height: 14px; }
  .pill.primary { background: var(--accent); color: var(--accent-ink); border-color: transparent; font-weight: 600; }

  /* Transcript: newest at the bottom, just above the controls, like a voice assistant. */
  #transcript { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 10px;
                mask-image: linear-gradient(to bottom, transparent 0, #000 40px); }
  #transcript::before { content: ''; flex: 1; }
  /* Empty state: shown until the first message, gone once there is a conversation. */
  #welcome { display: flex; flex-direction: column; align-items: center; gap: 6px; padding: 28px 16px 0; text-align: center; }
  body:has(#transcript .msg) #welcome { display: none; }
  #welcome .duck { width: 88px; height: 88px; border-radius: 50%; display: grid; place-items: center;
                   background: color-mix(in srgb, #ffd23f 16%, var(--bubble)); border: 4px solid #ffd23f;
                   margin-bottom: 8px; }
  #welcome .duck svg { width: 56px; height: 56px; }
  #welcome h1 { font-size: 20px; font-weight: 700; margin: 0; letter-spacing: .2px; }
  #welcome p { font-size: 12px; margin: 0; opacity: .7; }
  .msg { max-width: 88%; padding: 10px 14px; border-radius: 18px; line-height: 1.45; font-size: 13.5px;
         background: var(--bubble); border: 1px solid var(--edge); align-self: flex-start; animation: rise .25s ease-out; }
  .msg.user { align-self: flex-end; background: color-mix(in srgb, var(--accent) 22%, transparent);
              border-color: color-mix(in srgb, var(--accent) 45%, transparent); }
  .msg.ack { font-style: italic; }
  .msg.task { align-self: stretch; max-width: 100%; border-radius: 14px; border: 1.5px solid var(--accent);
              background: color-mix(in srgb, var(--accent) 10%, transparent); font-size: 14px; }
  .msg.task.past { opacity: 1; }
  .msg .w { opacity: 0; transition: opacity .18s; }
  .msg .w.on { opacity: 1; }
  .msg .k { display: block; font-size: 10.5px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin-bottom: 2px; }
  .msg.past { opacity: .62; }
  .msg.diagram { max-width: 100%; width: 100%; background: var(--vscode-editor-background); overflow-x: auto; text-align: center;
                 cursor: zoom-in; padding: 14px; }
  .msg.diagram.past { opacity: 1; }
  .msg.diagram svg { max-width: 100%; height: auto; min-width: min(100%, 320px); }
  .msg.diagram svg text, .msg.diagram svg .nodeLabel { font-size: 15px !important; font-weight: 500; }
  .msg.diagram .hint { display: block; font-size: 11px; color: var(--muted); margin-top: 6px; }
  /* Click a diagram to see it full size over the panel; click again to close. */
  .msg.diagram.zoom { position: fixed; inset: 8px; z-index: 10; max-width: none; overflow: auto; cursor: zoom-out;
                      box-shadow: 0 8px 40px rgba(0,0,0,.5); animation: none; }
  .msg.diagram.zoom svg { max-width: none; width: max(100%, 900px); }
  .msg.diagram pre { text-align: left; margin: 0; white-space: pre-wrap; font-size: 12px; }
  @keyframes rise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }

  .bar { display: none; align-items: center; justify-content: center; gap: 8px; flex-wrap: wrap; padding: 2px 16px 8px; }
  .bar.on { display: flex; }
  .bar .note { font-size: 12px; color: var(--muted); margin-right: 4px; }
  #status { text-align: center; font-size: 12px; color: var(--muted); min-height: 18px; padding: 0 16px 6px; }

  /* Type instead of talking: same as the mic (interrupts while writing, answers a check-in, or starts a request). */
  #ask { display: flex; align-items: center; gap: 8px; margin: 4px 16px 16px; padding: 4px 4px 4px 14px;
         border-radius: 22px; background: var(--bubble); border: 1px solid var(--edge); }
  #ask:focus-within { border-color: var(--vscode-focusBorder); }
  #askText { flex: 1; min-width: 0; border: none; outline: none; background: transparent; color: var(--vscode-foreground);
             font: inherit; font-size: 13.5px; padding: 6px 0; }
  #askText::placeholder { color: var(--muted); }

  /* Controls: clear - mic - play, centred at the bottom. */
  .controls { display: flex; align-items: center; justify-content: center; gap: 28px; padding: 14px 0 12px; }
  .round { border: none; padding: 0; cursor: pointer; border-radius: 50%; display: grid; place-items: center;
           position: relative; transition: transform .15s ease, opacity .2s, background .2s; }
  .round:focus-visible { outline: 2px solid var(--vscode-focusBorder); outline-offset: 4px; }
  .round:active { transform: scale(.94); }
  .round svg { width: 46%; height: 46%; }
  .small { width: 44px; height: 44px; background: var(--bubble); color: var(--vscode-foreground); border: 1px solid var(--edge); }
  .small:hover { background: color-mix(in srgb, var(--vscode-foreground) 14%, transparent); }
  #play svg { width: 42%; height: 42%; }
  #send { width: 32px; height: 32px; background: var(--accent); color: var(--accent-ink); flex: none; }
  #send:disabled { opacity: .35; cursor: default; }
  #send svg { width: 55%; height: 55%; }

  #mic { width: 88px; height: 88px; background: var(--accent); color: var(--accent-ink);
         box-shadow: 0 6px 18px color-mix(in srgb, var(--accent) 35%, transparent); }
  #mic svg { width: 40%; height: 40%; }
  #mic::before, #mic::after { content: ''; position: absolute; border-radius: 50%; pointer-events: none; }
  #mic::before { inset: -8px; border: 3px solid transparent; opacity: 0; transition: opacity .2s; }
  #mic::after { inset: 0; opacity: 0; }
  #mic.thinking::before { opacity: 1; border-top-color: var(--accent); border-right-color: color-mix(in srgb, var(--accent) 45%, transparent);
                          animation: spin 2.4s linear infinite; }
  #mic.speaking { animation: breathe 2.2s ease-in-out infinite; }
  #mic.speaking::after { animation: ripple 2.2s ease-out infinite; background: var(--accent); }
  #mic.typing::before { opacity: 1; border-color: color-mix(in srgb, var(--accent) 35%, transparent); }
  #mic.asking::before { opacity: 1; border-color: var(--accent); animation: breatheRing 2.6s ease-in-out infinite; }
  #mic.listening { background: var(--live); color: #fff; box-shadow: 0 6px 18px color-mix(in srgb, var(--live) 40%, transparent); }
  #mic.listening::after { animation: ripple 1.8s ease-out infinite; background: var(--live); }
  /* hands-free: a red ring stays on the mic while it is listening */
  #mic.live { box-shadow: 0 0 0 4px var(--live), 0 6px 18px color-mix(in srgb, var(--live) 35%, transparent); }
  /* measurable waits (reading weights, prefilling): the spinner becomes a ring that fills up */
  #mic.progress::before { opacity: 1; border: none; animation: none; inset: -9px;
    background: conic-gradient(var(--accent) calc(var(--p, 0) * 1%), color-mix(in srgb, var(--accent) 18%, transparent) 0);
    -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 4px), #000 calc(100% - 4px));
            mask: radial-gradient(farthest-side, transparent calc(100% - 4px), #000 calc(100% - 4px)); }
  @keyframes spin { to { transform: rotate(360deg); } }
  @keyframes breathe { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.06); } }
  @keyframes breatheRing { 0%, 100% { opacity: .35; } 50% { opacity: 1; } }
  @keyframes ripple { from { transform: scale(1); opacity: .45; } to { transform: scale(1.75); opacity: 0; } }
  @media (prefers-reduced-motion: reduce) {
    #mic.thinking::before { animation-duration: 5s; }
    #mic.speaking, #mic.speaking::after, #mic.listening::after, #mic.asking::before { animation: none; }
  }
</style></head><body>
<header>
  <div class="brand">DuckyCode<span>this code ducks!</span></div>
  <div class="seg" role="group" aria-label="Mode">
    <button id="modeAuto" title="Auto: writes straight through">Auto</button>
    <button id="modeStep" title="Step: pauses after each part to check it makes sense">Step</button>
  </div>
  <button id="explain" class="pill" title="Explain the codebase, or just the code you highlighted, without changing it">${ICONS.bulb}Explain</button>
</header>
<div id="welcome"><div class="duck"><svg viewBox="0 0 64 64" aria-hidden="true"><ellipse cx="30" cy="44" rx="22" ry="13" fill="#ffd23f"/><path d="M10 40c-4-1-6-5-4-8 3 2 6 3 9 3z" fill="#ffd23f"/><circle cx="38" cy="24" r="12" fill="#ffd23f"/><path d="M48 24c6 0 10 1 11 3-2 3-7 3-12 2z" fill="#ff8c1a"/><circle cx="41" cy="21" r="2.2" fill="#1f1f1f"/><path d="M22 44c5 5 14 5 18 0" stroke="#e6b400" stroke-width="2.5" fill="none" stroke-linecap="round"/></svg></div><h1>DuckyCode</h1><p>This code ducks!!</p></div>
<div id="transcript" aria-live="polite"></div>
<div id="checkin" class="bar">
  <button id="yes" class="pill primary">Yes, continue</button>
  <button id="more" class="pill">Explain more</button>
</div>
<div id="pending" class="bar">
  <span class="note" id="pendingNote"></span>
  <button id="keep" class="pill primary">Keep changes</button>
  <button id="undo" class="pill">Undo changes</button>
</div>
<div id="status"></div>
<div class="controls">
  <button id="clear" class="round small" title="Start over: clear the conversation and undo its code changes" aria-label="Start over">${ICONS.clear}</button>
  <button id="mic" class="round" title="Talk to DuckyCode (press, talk, press again)" aria-label="Talk to DuckyCode" aria-pressed="false">${ICONS.mic}</button>
  <button id="play" class="round small" title="Start pair programming" aria-label="Start pair programming">${ICONS.play}</button>
</div>
<form id="ask" autocomplete="off">
  <input id="askText" type="text" placeholder="Type a change, a question, or a request…" aria-label="Type a change, a question, or a request">
  <button id="send" class="round" type="submit" title="Send" aria-label="Send" disabled>${ICONS.send}</button>
</form>
<script nonce="${nonce}" src="${mermaidUri}"></script>
<script nonce="${nonce}">
  const vscode = acquireVsCodeApi();
  const $ = id => document.getElementById(id);
  for (const id of ['clear', 'mic', 'play', 'explain', 'yes', 'more', 'keep', 'undo']) {
    $(id).onclick = () => vscode.postMessage({ cmd: id });
  }
  $('modeAuto').onclick = () => vscode.postMessage({ cmd: 'mode', manual: false });
  $('modeStep').onclick = () => vscode.postMessage({ cmd: 'mode', manual: true });
  $('askText').addEventListener('input', () => { $('send').disabled = !$('askText').value.trim(); });
  $('ask').addEventListener('submit', e => {
    e.preventDefault();
    const text = $('askText').value.trim();
    if (!text) { return; }
    vscode.postMessage({ cmd: 'say', text });
    $('askText').value = '';
    $('send').disabled = true;
  });

  const ICON = { play: ${JSON.stringify(ICONS.play)}, stop: ${JSON.stringify(ICONS.stop)} };
  const LABEL = { plan: 'plan', explain: 'why', user: 'you', task: 'task' };
  const STATUS = { idle: '', thinking: 'thinking…', speaking: '', typing: 'writing…', listening: 'listening… tap again to send',
                   asking: 'waiting for you' };
  let tps = '';
  let showingPlay = true;
  let progress = null;   // 0..1 while a measurable wait is going on, else null
  let diagrams = 0;
  let live = false;           // hands-free listening on
  let busy = false;           // the backend is getting ready (queued, loading, warming up, preparing)
  let micState = 'idle';
  let streaming = null;       // the line being revealed as it is spoken: { words, timer }

  function finishStream() {
    if (!streaming) { return; }
    clearInterval(streaming.timer);
    for (const w of streaming.words) { w.classList.add('on'); }
    streaming = null;
  }
  /** Show a spoken line word by word, at the pace it is being said. */
  function streamText(div, text, ms) {
    const parts = text.split(/(\\s+)/);
    const words = [];
    for (const p of parts) {
      if (!p) { continue; }
      if (/^\\s+$/.test(p)) { div.appendChild(document.createTextNode(p)); continue; }
      const w = document.createElement('span');
      w.className = 'w';
      w.textContent = p;
      div.appendChild(w);
      words.push(w);
    }
    let i = 0;
    const step = Math.max(60, Math.min(700, ms / Math.max(1, words.length)));
    const tick = () => {
      if (i < words.length) { words[i++].classList.add('on'); scrollDown(); }
      if (i >= words.length) { finishStream(); }
    };
    streaming = { words, timer: setInterval(tick, step) };
    tick();
  }
  function applyMic() {
    const state = busy && micState === 'idle' ? 'thinking' : micState;
    $('mic').className = 'round ' + state + (live ? ' live' : '');
    $('mic').setAttribute('aria-pressed', String(live));
    applyProgress();
  }

  if (window.mermaid) {
    // Plain, high-contrast diagrams that match the editor: neutral boxes, a duck-yellow outline, readable text.
    const dark = !document.body.classList.contains('vscode-light');
    const c = dark
      ? { bg: '#1e1e1e', box: '#2d2d30', text: '#f3f3f3', line: '#c8c8c8', edge: '#ffc83d' }
      : { bg: '#ffffff', box: '#f7f7f7', text: '#1f1f1f', line: '#555555', edge: '#b8860b' };
    window.mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'base',
      flowchart: { htmlLabels: false, curve: 'basis' },
      themeVariables: {
        darkMode: dark, background: c.bg, fontSize: '14px',
        primaryColor: c.box, primaryTextColor: c.text, primaryBorderColor: c.edge, fontFamily: 'var(--vscode-font-family), sans-serif',
        secondaryColor: c.box, secondaryTextColor: c.text, secondaryBorderColor: c.edge,
        tertiaryColor: c.box, tertiaryTextColor: c.text, tertiaryBorderColor: c.edge,
        mainBkg: c.box, nodeBorder: c.edge, nodeTextColor: c.text, textColor: c.text,
        lineColor: c.line, edgeLabelBackground: c.bg, clusterBkg: c.bg, clusterBorder: c.line, titleColor: c.text,
      } });
  }

  function setStatus(text) { $('status').textContent = text; }
  function applyProgress() {
    const mic = $('mic');
    const on = typeof progress === 'number';
    mic.classList.toggle('progress', on);
    if (on) { mic.style.setProperty('--p', String(Math.round(progress * 100))); }
  }
  function addBubble(kind) {
    const t = $('transcript');
    for (const old of t.querySelectorAll('.msg:not(.past)')) { old.classList.add('past'); }
    const div = document.createElement('div');
    div.className = 'msg ' + kind;
    t.appendChild(div);
    while (t.querySelectorAll('.msg').length > 40) { t.querySelector('.msg').remove(); }
    return div;
  }
  function scrollDown() { const t = $('transcript'); t.scrollTop = t.scrollHeight; }

  async function renderDiagram(source) {
    const div = addBubble('diagram');
    try {
      if (!window.mermaid) { throw new Error('renderer not loaded'); }
      // Drop any colours the model picked itself (style / classDef / class / linkStyle lines).
      // Top to bottom fits a narrow side panel far better than left to right (which shrinks the text).
      const plain = source.split('\\n').filter(l => !/^\\s*(style|classDef|class|linkStyle)\\s/.test(l)).join('\\n')
        .replace(/^(\\s*(?:graph|flowchart))\\s+(LR|RL)\\b/m, '$1 TD');
      const { svg } = await window.mermaid.render('ducky-diagram-' + (++diagrams), plain);
      div.innerHTML = svg;   // sanitized by mermaid (securityLevel strict)
      const hint = document.createElement('span');
      hint.className = 'hint';
      hint.textContent = 'click to enlarge';
      div.appendChild(hint);
      div.onclick = () => { div.classList.toggle('zoom'); hint.textContent = div.classList.contains('zoom') ? 'click to close' : 'click to enlarge'; };
    } catch (e) {
      const pre = document.createElement('pre');
      pre.textContent = source;
      div.replaceChildren(pre);
    }
    scrollDown();
  }

  window.addEventListener('message', ({ data: m }) => {
    if (m.type === 'caption') {
      if (m.kind === 'status') { setStatus(m.text); return; }
      finishStream();
      const div = addBubble(m.kind);
      if (LABEL[m.kind]) { const k = document.createElement('span'); k.className = 'k'; k.textContent = LABEL[m.kind]; div.appendChild(k); }
      if (m.ms) { streamText(div, m.text, m.ms); } else { div.appendChild(document.createTextNode(m.text)); }
      scrollDown();
    } else if (m.type === 'diagram') {
      renderDiagram(m.source);
    } else if (m.type === 'progress') {
      progress = m.value;
      applyProgress();
    } else if (m.type === 'ui') {
      micState = m.state;
      if (m.state !== 'thinking') { progress = null; }
      applyMic();
      const play = !m.generating;
      if (play !== showingPlay) {
        showingPlay = play;
        $('play').innerHTML = play ? ICON.play : ICON.stop;
        $('play').title = play ? 'Start pair programming' : 'Stop';
        $('play').setAttribute('aria-label', $('play').title);
      }
      const s = (live && m.state === 'idle') ? 'listening: just talk' : (STATUS[m.state] || '');
      setStatus(m.state === 'typing' && tps ? s + '  ·  ' + tps : s);
    } else if (m.type === 'endstream') {
      finishStream();
    } else if (m.type === 'busy') {
      busy = !!m.on;
      applyMic();
    } else if (m.type === 'handsfree') {
      live = !!m.on;
      applyMic();
    } else if (m.type === 'tps') {
      tps = m.value.toFixed(1) + ' tok/s';
    } else if (m.type === 'mode') {
      $('modeAuto').classList.toggle('on', !m.manual);
      $('modeStep').classList.toggle('on', !!m.manual);
    } else if (m.type === 'checkin') {
      $('checkin').classList.toggle('on', !!m.on);
      $('askText').placeholder = m.on ? 'Say "yes" to go on, or ask a question…' : 'Type a change, a question, or a request…';
    } else if (m.type === 'pending') {
      $('pending').classList.toggle('on', !!m.on);
      $('pendingNote').textContent = m.on ? m.lines + ' line' + (m.lines === 1 ? '' : 's') + ' changed' +
        (m.files > 1 ? ' in ' + m.files + ' files' : '') : '';
    } else if (m.type === 'clear') {
      finishStream();
      $('transcript').replaceChildren();
      setStatus('');
    }
  });
  vscode.postMessage({ cmd: 'ready' });
</script></body></html>`;
}

