import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";

const WATCH_INTERVAL_MS = 10_000;
const RESPAWN_MIN_GAP_MS = 60_000;
const DEFAULT_PORTS = [8765, 1917];

type WatchLogger = {
  info?(message: string, data?: Record<string, unknown>): void;
  warn?(message: string, data?: Record<string, unknown>): void;
};
type WatchConfig = { local?: { url?: string } };

function hermesHome(): string {
  if (process.env.HERMES_HOME) return process.env.HERMES_HOME;
  if (process.platform === "win32") {
    const localAppData = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
    return path.join(localAppData, "hermes");
  }
  return path.join(os.homedir(), ".hermes");
}

function bridgePaths() {
  const home = hermesHome();
  const localVoice = path.join(home, "hermes-live", "local-voice");
  return {
    home,
    bridge: path.join(localVoice, "bridge"),
    pythonw: path.join(localVoice, ".venv", "Scripts", "pythonw.exe"),
    runner: path.join(localVoice, "bridge", "spawn_voice_stack.py"),
    powershell: path.join(localVoice, "bridge", "start_voice_stack.ps1"),
  };
}

function isLocalRealtimeUrl(value: string | undefined): { loopback: boolean; port: number } {
  try {
    const url = new URL(value ?? "");
    const host = url.hostname.toLowerCase();
    const loopback = host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]";
    return { loopback, port: Number(url.port || (url.protocol === "wss:" ? 443 : 80)) };
  } catch {
    return { loopback: false, port: 0 };
  }
}

export function localVoiceUrl(config: WatchConfig | undefined): string {
  return config?.local?.url || "";
}

export function portOpen(port: number, timeoutMs = 600): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = net.connect({ host: "127.0.0.1", port });
    let done = false;
    const finish = (value: boolean) => {
      if (done) return;
      done = true;
      socket.destroy();
      resolve(value);
    };
    socket.setTimeout(timeoutMs, () => finish(false));
    socket.once("connect", () => finish(true));
    socket.once("error", () => finish(false));
  });
}

let lastSpawnAt = 0;

export function spawnLocalVoiceRunner(logger?: WatchLogger): boolean {
  const now = Date.now();
  if (now - lastSpawnAt < RESPAWN_MIN_GAP_MS) return false;
  lastSpawnAt = now;
  const paths = bridgePaths();
  const env: NodeJS.ProcessEnv = { ...process.env, HERMES_HOME: paths.home, PYTHONUTF8: "1" };
  delete env.PYTHONPATH;
  delete env.PYTHONHOME;
  try {
    if (process.platform === "win32" && existsSync(paths.pythonw) && existsSync(paths.runner)) {
      const child = spawn(paths.pythonw, [paths.runner], {
        cwd: paths.bridge,
        detached: true,
        stdio: "ignore",
        windowsHide: true,
        env,
      });
      child.unref();
      logger?.info?.("local voice stack watchdog: launched spawn_voice_stack runner", { bridge: paths.bridge });
      return true;
    }
    if (process.platform === "win32" && existsSync(paths.powershell) && existsSync(paths.runner)) {
      const child = spawn("powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", paths.powershell], {
        cwd: paths.bridge,
        detached: true,
        stdio: "ignore",
        windowsHide: true,
        env,
      });
      child.unref();
      logger?.info?.("local voice stack watchdog: launched start_voice_stack.ps1", { bridge: paths.bridge });
      return true;
    }
    logger?.warn?.("local voice stack watchdog: runner files not found", {
      pythonw: paths.pythonw,
      runner: paths.runner,
    });
    return false;
  } catch (error) {
    logger?.warn?.("local voice stack watchdog: launch failed", {
      error: error instanceof Error ? error.message : String(error),
    });
    return false;
  }
}

export async function ensureLocalStackUp(
  config: WatchConfig | undefined,
  logger?: WatchLogger,
  waitMs = 25_000,
): Promise<boolean> {
  const url = localVoiceUrl(config);
  const parsed = isLocalRealtimeUrl(url);
  if (!parsed.loopback || parsed.port !== 8765) return true;
  if (await portOpen(8765)) return true;
  logger?.info?.("local voice stack unavailable on 8765 — starting it now", { url });
  spawnLocalVoiceRunner(logger);
  const deadline = Date.now() + waitMs;
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    if (await portOpen(8765)) return true;
  }
  return await portOpen(8765);
}

export function startLocalStackWatchdog({ config, logger }: { config?: WatchConfig; logger?: WatchLogger } = {}): () => void {
  if ((process.env.HERMES_LIVE_LOCAL_STACK_WATCHDOG ?? "").toLowerCase() === "0") return () => undefined;
  const url = localVoiceUrl(config);
  if (url) {
    const parsed = isLocalRealtimeUrl(url);
    if (!parsed.loopback || parsed.port !== 8765) return () => undefined;
  }
  let busy = false;
  const tick = async () => {
    if (busy) return;
    busy = true;
    try {
      const checks = await Promise.all(DEFAULT_PORTS.map((port) => portOpen(port)));
      const missing = DEFAULT_PORTS.filter((_, index) => !checks[index]);
      if (missing.length) {
        logger?.info?.("local voice stack watchdog: ports down — ensuring local stack", { missing });
        spawnLocalVoiceRunner(logger);
      }
    } catch (error) {
      logger?.warn?.("local voice stack watchdog tick failed", {
        error: error instanceof Error ? error.message : String(error),
      });
    } finally {
      busy = false;
    }
  };
  const timer = setInterval(() => void tick(), WATCH_INTERVAL_MS);
  timer.unref?.();
  void tick();
  return () => clearInterval(timer);
}
