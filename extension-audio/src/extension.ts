// Runs on the user's machine (extensionKind "ui"), so narration plays on their speakers and the mic is theirs,
// even when the main DuckyCode extension runs on a remote machine over Remote-SSH. All text and paths reach
// child processes through stdin or environment variables, never through a command line that gets parsed.
import * as vscode from 'vscode';
import * as cp from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import * as readline from 'readline';

const isWin = process.platform === 'win32';
let log: vscode.OutputChannel | undefined;
function say(line: string) { log?.appendLine(`${new Date().toLocaleTimeString()} ${line}`); }
const isMac = process.platform === 'darwin';

function which(bin: string): boolean {
    const exts = isWin ? ['.exe', '.cmd', ''] : [''];
    return (process.env.PATH ?? '').split(path.delimiter).some(dir => exts.some(e => fs.existsSync(path.join(dir, bin + e))));
}

/** A child process that answers each request with one stdout line. */
class LineProcess {
    private waiters: Array<(line: string) => void> = [];
    constructor(readonly proc: cp.ChildProcess) {
        readline.createInterface({ input: proc.stdout! }).on('line', line => this.waiters.shift()?.(line.trim()));
        proc.on('exit', () => { for (const w of this.waiters.splice(0)) { w('exit'); } });
    }
    next(): Promise<string> {
        return new Promise(resolve => this.waiters.push(resolve));
    }
    alive(): boolean {
        return this.proc.exitCode === null && !this.proc.killed;
    }
}

function powershell(script: string, env: NodeJS.ProcessEnv = {}): cp.ChildProcess {
    return cp.spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', script],
        { env: { ...process.env, ...env }, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true });
}

// ── Speech ───────────────────────────────────────────────────────────────────

const SAPI = `
[Console]::InputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($env:DUCKY_VOICE) {
  $v = $s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name } | Where-Object { $_ -like "*$($env:DUCKY_VOICE)*" } | Select-Object -First 1
  if ($v) { $s.SelectVoice($v) }
}
$s.Rate = [int]$env:DUCKY_RATE
[Console]::Out.WriteLine('ready'); [Console]::Out.Flush()
while ($null -ne ($line = [Console]::In.ReadLine())) {
  $s.Speak($line)
  [Console]::Out.WriteLine('done'); [Console]::Out.Flush()
}`;

let sapi: LineProcess | undefined;
let speaking: cp.ChildProcess | undefined;

function estimateMs(text: string): number {
    return 300 + (text.split(/\s+/).length / 2.5) * 1000;
}

// While DuckyCode talks, the mic hears it too (there is no echo cancellation), so hands-free listening drops
// anything that overlaps its own voice.
let talking = 0;
let talkedUntil = 0;
async function talk<T>(fn: () => Promise<T>): Promise<T> {
    talking++;
    try { return await fn(); } finally { talking--; talkedUntil = Date.now(); }
}

async function speak(text: string): Promise<void> {
    return talk(() => speakNow(text));
}

async function speakNow(text: string): Promise<void> {
    const line = text.replace(/[\r\n]+/g, ' ').trim();
    if (!line) { return; }
    const cfg = vscode.workspace.getConfiguration('duckyAudio');
    if (isWin) {
        if (!sapi?.alive()) {
            sapi = new LineProcess(powershell(SAPI, {
                DUCKY_VOICE: cfg.get<string>('voice', ''), DUCKY_RATE: String(cfg.get<number>('rate', 0)),
            }));
            await sapi.next();   // 'ready'
        }
        const done = sapi.next();
        sapi.proc.stdin!.write(line + '\n');
        await done;
        return;
    }
    const cmd = isMac ? ['say', ...(cfg.get<string>('voice') ? ['-v', cfg.get<string>('voice')!] : [])]
        : which('espeak-ng') ? ['espeak-ng', '--stdin'] : undefined;
    if (!cmd) { await new Promise(r => setTimeout(r, estimateMs(line))); return; }
    await new Promise<void>(resolve => {
        speaking = cp.spawn(cmd[0], cmd.slice(1), { stdio: ['pipe', 'ignore', 'ignore'] });
        speaking.on('exit', () => resolve());
        speaking.on('error', () => resolve());
        speaking.stdin!.end(line);
    });
}

// Playing synthesized audio (the neural voice runs on the server; this machine only plays the WAV).
const WAV_PLAYER = `
[Console]::InputEncoding = [Text.Encoding]::UTF8
$p = New-Object System.Media.SoundPlayer
[Console]::Out.WriteLine('ready'); [Console]::Out.Flush()
while ($null -ne ($line = [Console]::In.ReadLine())) {
  try { $p.SoundLocation = $line; $p.Load(); $p.PlaySync() } catch { }
  [Console]::Out.WriteLine('done'); [Console]::Out.Flush()
}`;

let wavPlayer: LineProcess | undefined;

async function playWav(b64: string): Promise<void> {
    return talk(() => playWavNow(b64));
}

async function playWavNow(b64: string): Promise<void> {
    const file = path.join(os.tmpdir(), `ducky-say-${process.pid}-${Date.now()}.wav`);
    fs.writeFileSync(file, Buffer.from(String(b64 ?? ''), 'base64'));
    try {
        if (isWin) {
            if (!wavPlayer?.alive()) {
                wavPlayer = new LineProcess(powershell(WAV_PLAYER));
                await wavPlayer.next();   // 'ready'
            }
            const done = wavPlayer.next();
            wavPlayer.proc.stdin!.write(file + '\n');
            await done;
            return;
        }
        const cmd = isMac ? ['afplay'] : which('paplay') ? ['paplay'] : which('aplay') ? ['aplay', '-q'] : undefined;
        if (!cmd) { return; }
        await new Promise<void>(resolve => {
            speaking = cp.spawn(cmd[0], [...cmd.slice(1), file], { stdio: 'ignore' });
            speaking.on('exit', () => resolve());
            speaking.on('error', () => resolve());
        });
    } finally {
        fs.rmSync(file, { force: true });
    }
}

function stopSpeaking() {
    // Killing is the reliable way to cut a sentence off mid-word; the players restart on the next line.
    sapi?.proc.kill();
    sapi = undefined;
    wavPlayer?.proc.kill();
    wavPlayer = undefined;
    speaking?.kill();
    speaking = undefined;
}

// ── Microphone ───────────────────────────────────────────────────────────────

// Windows' built-in MCI recorder (winmm.dll): no install, 16 kHz mono 16-bit, which is what whisper expects.
const MCI_RECORD = `
$sig = '[DllImport("winmm.dll", CharSet = CharSet.Unicode)] public static extern int mciSendString(string command, System.Text.StringBuilder buffer, int bufferSize, System.IntPtr hwndCallback);'
$mci = Add-Type -MemberDefinition $sig -Name Mci -Namespace DuckyCode -PassThru
function M($c) { $r = $mci::mciSendString($c, $null, 0, [IntPtr]::Zero); if ($r -ne 0) { [Console]::Out.WriteLine("error $r $c"); [Console]::Out.Flush(); exit 1 } }
M 'open new type waveaudio alias ducky'
M 'set ducky bitspersample 16 channels 1 samplespersec 16000 bytespersec 32000 alignment 2'
M 'record ducky'
[Console]::Out.WriteLine('recording'); [Console]::Out.Flush()
[void][Console]::In.ReadLine()
M ('save ducky "' + $env:DUCKY_WAV + '"')
M 'close ducky'
[Console]::Out.WriteLine('saved'); [Console]::Out.Flush()`;

let recorder: { proc: LineProcess; file: string } | undefined;

async function startRecording(): Promise<void> {
    if (recorder) { return; }
    const file = path.join(os.tmpdir(), `ducky-${process.pid}-${Date.now()}.wav`);
    let proc: cp.ChildProcess;
    if (isWin) {
        proc = powershell(MCI_RECORD, { DUCKY_WAV: file });
    } else if (which('rec')) {
        proc = cp.spawn('rec', ['-q', '-c', '1', '-r', '16000', '-b', '16', file], { stdio: ['pipe', 'pipe', 'ignore'] });
    } else if (which('arecord')) {
        proc = cp.spawn('arecord', ['-q', '-f', 'S16_LE', '-r', '16000', '-c', '1', file], { stdio: ['pipe', 'pipe', 'ignore'] });
    } else {
        throw new Error('no recorder found (need Windows, sox "rec", or arecord)');
    }
    const lp = new LineProcess(proc);
    if (isWin) {
        const first = await lp.next();
        if (first !== 'recording') {
            proc.kill();
            throw new Error(`Windows could not open the microphone (${first}). Check Settings > Privacy & security > ` +
                `Microphone: "Microphone access" and "Let desktop apps access your microphone" must be on.`);
        }
    }
    recorder = { proc: lp, file };
}

/** Loudest sample in a PCM WAV, 0..1 (0 means the recording is pure silence). */
function wavPeak(wav: Buffer): number {
    let bits = 16;
    let pos = 12;
    while (pos + 8 <= wav.length) {
        const id = wav.toString('ascii', pos, pos + 4);
        const size = wav.readUInt32LE(pos + 4);
        const body = pos + 8;
        if (id === 'fmt ') { bits = wav.readUInt16LE(body + 14); }
        if (id === 'data') {
            let peak = 0;
            const end = Math.min(body + size, wav.length);
            if (bits === 8) {
                for (let i = body; i < end; i++) { peak = Math.max(peak, Math.abs(wav[i] - 128) / 128); }
            } else {
                for (let i = body; i + 1 < end; i += 2) { peak = Math.max(peak, Math.abs(wav.readInt16LE(i)) / 32768); }
            }
            return peak;
        }
        pos = body + size + (size % 2);
    }
    return 0;
}

const SILENT_HELP = 'The recording was silent. On Windows check: (1) Settings > Privacy & security > Microphone: ' +
    '"Microphone access" and "Let desktop apps access your microphone" are on; (2) Settings > System > Sound > ' +
    'Input: the right microphone is selected, not muted, and its volume is up. ' +
    'Then try "DuckyCode Audio: Test the Microphone".';

async function stopRecording(): Promise<string> {
    const wav = await finishRecording();
    if (wavPeak(wav) < 0.004) { throw new Error(SILENT_HELP); }
    return wav.toString('base64');
}

async function finishRecording(): Promise<Buffer> {
    const r = recorder;
    recorder = undefined;
    if (!r) { throw new Error('not recording'); }
    if (isWin) {
        const saved = r.proc.next();
        r.proc.proc.stdin!.write('\n');
        const result = await saved;
        if (result !== 'saved') { throw new Error(`microphone: ${result}`); }
    } else {
        await new Promise<void>(resolve => { r.proc.proc.on('exit', () => resolve()); r.proc.proc.kill('SIGINT'); });
    }
    const wav = fs.readFileSync(r.file);
    fs.rmSync(r.file, { force: true });
    return wav;
}

/** Record 3 seconds, report the level, and play it back so the user hears exactly what DuckyCode heard. */
async function testMic() {
    await startRecording();
    await vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: 'DuckyCode Audio: recording 3 seconds, say something…' },
        () => new Promise(r => setTimeout(r, 3000)));
    const wav = await finishRecording();
    const peak = wavPeak(wav);
    const level = Math.round(peak * 100);
    if (peak < 0.004) {
        vscode.window.showWarningMessage(`DuckyCode Audio: ${SILENT_HELP}`);
        return;
    }
    vscode.window.showInformationMessage(`DuckyCode Audio: the microphone works (peak level ${level}%). Playing it back…`);
    await playWav(wav.toString('base64'));
}

// ── Hands-free listening ─────────────────────────────────────────────────────

// Windows' built-in speech recognizer used only to find where each spoken phrase starts and ends (its own
// transcript is ignored): it hands back the audio of every phrase, which goes to whisper like a recording.
const LISTEN = `
Add-Type -AssemblyName System.Speech
function Out($t) { [Console]::Out.WriteLine($t); [Console]::Out.Flush() }
$all = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers()
$info = ($all | Where-Object { $_.Culture.Name -like 'en-*' } | Select-Object -First 1)
if (-not $info) { $info = $all | Select-Object -First 1 }
if (-not $info) { Out 'error no speech recognizer is installed (Settings > Time & language > Speech)'; exit 1 }
try {
  $r = New-Object System.Speech.Recognition.SpeechRecognitionEngine $info
  $r.SetInputToDefaultAudioDevice()
  $r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
  $r.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(900)
  $r.EndSilenceTimeoutAmbiguous = [TimeSpan]::FromMilliseconds(1100)
} catch { Out ('error ' + $_.Exception.Message); exit 1 }
Register-ObjectEvent $r SpeechDetected -SourceIdentifier det | Out-Null
Register-ObjectEvent $r SpeechRecognized -SourceIdentifier got | Out-Null
Register-ObjectEvent $r SpeechRecognitionRejected -SourceIdentifier got2 | Out-Null
$r.RecognizeAsync([System.Speech.Recognition.RecognizeMode]::Multiple)
Out 'listening'
$n = 0
while ($true) {
  $e = Wait-Event
  Remove-Event -EventIdentifier $e.EventIdentifier
  if ($e.SourceIdentifier -eq 'det') { Out 'speech'; continue }
  $a = $e.SourceEventArgs.Result.Audio
  if ($null -eq $a) { continue }
  $n++
  $f = Join-Path $env:DUCKY_DIR ('ducky-heard-' + $PID + '-' + $n + '.wav')
  $fs = [IO.File]::Create($f); $a.WriteToWaveStream($fs); $fs.Close()
  Out ('audio ' + $f)
}`;

/** The format chunk and the samples of a PCM WAV. */
function wavParts(wav: Buffer): { fmt: Buffer; data: Buffer } | undefined {
    let pos = 12;
    let fmt: Buffer | undefined;
    while (pos + 8 <= wav.length) {
        const id = wav.toString('ascii', pos, pos + 4);
        const size = wav.readUInt32LE(pos + 4);
        if (id === 'fmt ') { fmt = wav.subarray(pos + 8, pos + 8 + size); }
        if (id === 'data') { return fmt && { fmt, data: wav.subarray(pos + 8, Math.min(pos + 8 + size, wav.length)) }; }
        pos += 8 + size + (size % 2);
    }
    return undefined;
}

/** Join the phrases of one utterance (all from the same recognizer, so the same format) into one WAV. */
function joinWavs(wavs: Buffer[]): Buffer {
    if (wavs.length === 1) { return wavs[0]; }
    const parts = wavs.map(wavParts).filter((p): p is { fmt: Buffer; data: Buffer } => !!p);
    const data = Buffer.concat(parts.map(p => p.data));
    const fmt = parts[0].fmt;
    const head = Buffer.alloc(12 + 8 + fmt.length + 8);
    head.write('RIFF', 0, 'ascii');
    head.writeUInt32LE(head.length - 8 + data.length, 4);
    head.write('WAVE', 8, 'ascii');
    head.write('fmt ', 12, 'ascii');
    head.writeUInt32LE(fmt.length, 16);
    fmt.copy(head, 20);
    head.write('data', 20 + fmt.length, 'ascii');
    head.writeUInt32LE(data.length, 24 + fmt.length);
    return Buffer.concat([head, data]);
}

class Listener {
    private parts: Buffer[] = [];
    private overlap = false;
    private speechAt = 0;
    private flushTimer: NodeJS.Timeout | undefined;
    private ready: Array<string> = [];
    private waiters: Array<(b64: string) => void> = [];
    private proc: cp.ChildProcess | undefined;
    private stopped = false;

    async start(): Promise<void> {
        if (isWin) {
            this.proc = powershell(LISTEN, { DUCKY_DIR: os.tmpdir() });
            this.proc.stderr?.on('data', (d: Buffer) => say(`listener error: ${d.toString().trim()}`));
            const lines = readline.createInterface({ input: this.proc.stdout! });
            await new Promise<void>((resolve, reject) => {
                lines.on('line', raw => {
                    const line = raw.trim();
                    if (line !== 'speech') { say(`listener: ${line}`); }
                    if (line === 'listening') { resolve(); }
                    else if (line.startsWith('error')) { reject(new Error(`hands-free listening: ${line.slice(6)}`)); }
                    else if (line === 'speech') { this.onSpeech(); }
                    else if (line.startsWith('audio ')) { this.onAudio(line.slice(6)); }
                });
                this.proc!.on('exit', () => { reject(new Error('hands-free listening stopped')); this.stop(); });
            });
        } else if (which('rec')) {
            void this.recLoop();
        } else {
            throw new Error('hands-free listening needs Windows (or sox "rec")');
        }
    }

    /** Without Windows' recognizer: sox records one utterance at a time, ending after a second of silence. */
    private async recLoop() {
        let n = 0;
        while (!this.stopped) {
            const file = path.join(os.tmpdir(), `ducky-heard-${process.pid}-${++n}.wav`);
            await new Promise<void>(resolve => {
                this.proc = cp.spawn('rec', ['-q', '-c', '1', '-r', '16000', '-b', '16', file,
                    'silence', '1', '0.1', '2%', '1', '1.0', '2%'], { stdio: 'ignore' });
                this.proc.on('exit', () => resolve());
                this.proc.on('error', () => { this.stopped = true; resolve(); });
            });
            if (!this.stopped && fs.existsSync(file)) { this.onSpeech(); this.onAudio(file); }
        }
    }

    private onSpeech() {
        if (!this.speechAt) { this.speechAt = Date.now(); }
        if (this.flushTimer) { clearTimeout(this.flushTimer); this.flushTimer = undefined; }   // more is coming
    }

    private onAudio(file: string) {
        let wav: Buffer;
        try { wav = fs.readFileSync(file); } catch { return; } finally { fs.rmSync(file, { force: true }); }
        const began = this.speechAt || Date.now();
        this.speechAt = 0;
        // DuckyCode's own voice can be in here too (speakers, no echo cancellation): keep it anyway, and let the
        // editor remove its own words from the transcript, so the user can talk over it.
        const overlap = talking > 0 || began <= talkedUntil + 300;
        const peak = wavPeak(wav);
        say(`heard a phrase: ${(wav.length / 32000).toFixed(1)} s, level ${Math.round(peak * 100)}%${overlap ? ', while DuckyCode was talking' : ''}`);
        if (peak >= 0.004) { this.parts.push(wav); this.overlap ||= overlap; }
        // A pause inside a sentence splits it into phrases: wait a moment for the rest before sending it.
        if (this.parts.length) { this.flushTimer = setTimeout(() => this.flush(), 900); }
    }

    private flush() {
        this.flushTimer = undefined;
        if (!this.parts.length) { return; }
        const b64 = JSON.stringify({ wav: joinWavs(this.parts.splice(0)).toString('base64'), overlap: this.overlap });
        this.overlap = false;
        const w = this.waiters.shift();
        if (w) { w(b64); } else { this.ready = [...this.ready.slice(-2), b64]; }
    }

    next(): Promise<string> {
        if (this.ready.length) { return Promise.resolve(this.ready.shift()!); }
        if (this.stopped) { return Promise.resolve(''); }
        return new Promise(resolve => this.waiters.push(resolve));
    }

    stop() {
        this.stopped = true;
        if (this.flushTimer) { clearTimeout(this.flushTimer); }
        this.proc?.kill();
        for (const w of this.waiters.splice(0)) { w(''); }
    }
}

let listener: Listener | undefined;

async function startListening(): Promise<void> {
    if (listener) { return; }
    const l = new Listener();
    listener = l;
    say('starting hands-free listening');
    try {
        await l.start();
        say('listening');
    } catch (e) {
        say(`could not start listening: ${e instanceof Error ? e.message : e}`);
        l.stop();
        if (listener === l) { listener = undefined; }
        throw e;
    }
}

/** The next thing the user said, as JSON {wav: base64 WAV, overlap: DuckyCode was talking}, or '' once
 *  listening stops. */
function nextUtterance(): Promise<string> {
    return listener ? listener.next() : Promise.resolve('');
}

function stopListening() {
    listener?.stop();
    listener = undefined;
}

export function activate(ctx: vscode.ExtensionContext) {
    log = vscode.window.createOutputChannel('DuckyCode Audio');
    ctx.subscriptions.push(
        log,
        // Lets the main extension check this one is installed (calling it also wakes this extension up).
        vscode.commands.registerCommand('duckyAudio.ping', () => 'ok'),
        vscode.commands.registerCommand('duckyAudio.testVoice', async () => {
            await speak('Quack! DuckyCode can talk.');
            vscode.window.showInformationMessage('DuckyCode Audio: if you heard that, the speaker works.');
        }),
        vscode.commands.registerCommand('duckyAudio.testMic', () => testMic().catch(e =>
            vscode.window.showWarningMessage(`DuckyCode Audio: ${e instanceof Error ? e.message : e}`))),
        vscode.commands.registerCommand('duckyAudio.speak', (text: string) => speak(String(text ?? ''))),
        vscode.commands.registerCommand('duckyAudio.playWav', (b64: string) => playWav(b64)),
        vscode.commands.registerCommand('duckyAudio.stopSpeaking', stopSpeaking),
        vscode.commands.registerCommand('duckyAudio.startRecording', startRecording),
        vscode.commands.registerCommand('duckyAudio.stopRecording', stopRecording),
        vscode.commands.registerCommand('duckyAudio.startListening', startListening),
        vscode.commands.registerCommand('duckyAudio.nextUtterance', nextUtterance),
        vscode.commands.registerCommand('duckyAudio.stopListening', stopListening),
        { dispose: () => { stopSpeaking(); stopListening(); recorder?.proc.proc.kill(); } },
    );
}

export function deactivate() {
    stopSpeaking();
}
