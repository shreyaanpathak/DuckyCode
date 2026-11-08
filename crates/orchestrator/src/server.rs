use crate::config::Config;
use anyhow::{Context, Result};
use std::process::Stdio;
use tokio::process::{Child, Command};
use tracing::info;

/// Spawn llama-server as a child process and return the handle.
/// Stderr is forwarded to our stderr so logs are visible.
pub async fn spawn(bin: &str, cfg: &Config) -> Result<Child> {
    let model = cfg
        .model_path
        .as_deref()
        .context("MODEL_PATH must be set when LLAMA_SERVER_BIN is configured")?;

    let mut cmd = Command::new(bin);
    cmd.arg("-m").arg(model)
        .arg("--port").arg("8080")
        .arg("--ctx-size").arg("8192")
        .arg("--threads").arg(num_cpus().to_string())
        .arg("--no-webui")
        .arg("-ngl").arg(cfg.n_gpu_layers.to_string());

    if cfg.cpu_moe {
        cmd.arg("-cmoe");
    }
    if cfg.moe_cache_mib > 0 {
        cmd.arg("--moe-cache-mib").arg(cfg.moe_cache_mib.to_string());
    }

    // Log the full command.
    let args: Vec<_> = cmd.as_std().get_args().collect();
    info!("Spawning: {} {:?}", bin, args);

    let child = cmd
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("Failed to spawn llama-server: {bin}"))?;

    Ok(child)
}

fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
}
