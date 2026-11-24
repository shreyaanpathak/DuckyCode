/// Runtime configuration, all sourced from environment variables.
#[derive(Debug, Clone)]
pub struct Config {
    /// Base URL of the llama-server HTTP API.
    pub server_url: String,
    /// Path to the llama-server binary (optional — if set, we spawn it ourselves).
    pub llama_server_bin: Option<String>,
    /// Path to the GGUF model file (passed to llama-server if we spawn it).
    pub model_path: Option<String>,
    pub n_gpu_layers: i32,
    /// Keep MoE experts in CPU RAM (attention stays on the GPU).
    pub cpu_moe: bool,
    /// MoE GPU expert cache in MiB (0 = disabled).
    pub moe_cache_mib: u64,
    /// Typing speed before the model's speed has been measured (chars/sec, ~4 chars per token).
    pub typing_cps: f64,
    /// Human-looking bounds for the adaptive typing speed.
    pub min_cps: f64,
    pub max_cps: f64,
    /// Seconds of code the presenter tries to keep buffered to cover slow decode stretches.
    pub buffer_secs: f64,
    pub max_tokens: u32,
    /// Neural TTS server (tts_server.py) on the model's node; None falls back to the editor's system voice.
    pub tts_url: Option<String>,
    pub tts_voice: String,
    /// Speech-to-text (POST /stt); the same speech server as the voice unless overridden.
    pub stt_url: Option<String>,
    /// Natural beats around each spoken line, so typing does not run straight into speech and back.
    pub pause_before_ms: u64,
    pub pause_after_ms: u64,
    /// Step mode: the least time between two "does that make sense?" check-ins (0: at every new part).
    pub checkin_gap_secs: u64,
    /// Speak a short filler when nothing new has arrived for this long while the model is still working (0: off).
    pub filler_secs: f64,
    /// The pace the user follows, in tokens/s; the engine is asked for about this (DUCKY_TARGET_TPS).
    pub target_tps: f64,
    /// Where the engine reads its live target speed (LLAMA_TARGET_TPS_FILE on the engine's side), if anywhere.
    pub engine_target_file: Option<String>,
    /// Big/small split: a small model's server (DUCKY_SMALL_URL). The big model writes the plan, narration and edit
    /// operations; whenever it starts a line of code, the small model writes the code until the next spoken line
    /// or operation, and the big model takes over again.
    pub small_url: Option<String>,
    /// With the split: the big model checks the small model's held code and accepts it when P(yes) reaches this
    /// threshold, otherwise it writes line-addressed fixes. None (DUCKY_VERIFY unset or 0) types the code unchecked.
    pub verify_threshold: Option<f64>,
    /// Check the small model's code at least every this many lines (so typing does not wait for a whole file).
    pub verify_lines: usize,
    /// Most tokens the big model may spend on fixes for one checked segment.
    pub verify_fix_tokens: u32,
}

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// `~/.duckycode/<name>`, written by serve_demo.sh on the server node. The home directory is shared across
/// the cluster, so an orchestrator on the login node finds a server running on any compute node.
pub fn shared_file(name: &str) -> Option<String> {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    let text = std::fs::read_to_string(std::path::Path::new(&home).join(".duckycode").join(name)).ok()?;
    Some(text.trim().to_string()).filter(|t| !t.is_empty())
}

impl Config {
    pub fn from_env() -> Self {
        Self {
            server_url: std::env::var("LLAMA_SERVER_URL")
                .ok()
                .filter(|u| !u.is_empty())
                .or_else(|| shared_file("server_url"))
                .unwrap_or_else(|| "http://localhost:8080".into()),
            llama_server_bin: std::env::var("LLAMA_SERVER_BIN").ok(),
            model_path: std::env::var("MODEL_PATH").ok(),
            n_gpu_layers: env_or("N_GPU_LAYERS", 999),
            cpu_moe: std::env::var("CPU_MOE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(true),
            moe_cache_mib: env_or("MOE_CACHE_MIB", 0),
            typing_cps: env_or("TYPING_CPS", 10.0),
            min_cps: env_or("TYPING_MIN_CPS", 4.0),
            max_cps: env_or("TYPING_MAX_CPS", 16.0),
            buffer_secs: env_or("BUFFER_SECS", 3.0),
            tts_url: std::env::var("DUCKY_TTS_URL").ok().filter(|u| !u.is_empty()).or_else(|| shared_file("tts_url")),
            tts_voice: std::env::var("DUCKY_VOICE").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| "af_heart".into()),
            stt_url: std::env::var("DUCKY_STT_URL").ok().filter(|u| !u.is_empty())
                .or_else(|| std::env::var("DUCKY_TTS_URL").ok().filter(|u| !u.is_empty()))
                .or_else(|| shared_file("tts_url")),
            pause_before_ms: env_or("PAUSE_BEFORE_MS", 250),
            pause_after_ms: env_or("PAUSE_AFTER_MS", 400),
            checkin_gap_secs: env_or("DUCKY_CHECKIN_SECS", 45),
            filler_secs: env_or("DUCKY_FILLER_SECS", 3.0),
            target_tps: env_or("DUCKY_TARGET_TPS", 2.9),
            engine_target_file: std::env::var("DUCKY_ENGINE_TARGET_FILE").ok().filter(|f| !f.is_empty()),
            small_url: std::env::var("DUCKY_SMALL_URL").ok().filter(|u| !u.is_empty()),
            verify_threshold: Some(env_or("DUCKY_VERIFY", 0.0)).filter(|t| *t > 0.0),
            verify_lines: env_or("DUCKY_VERIFY_LINES", 20),
            verify_fix_tokens: env_or("DUCKY_VERIFY_FIX_TOKENS", 300),
            max_tokens: env_or("MAX_TOKENS", 1024),
        }
    }
}
