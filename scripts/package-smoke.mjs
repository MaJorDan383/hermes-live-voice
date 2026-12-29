import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { checkZodConsumers } from "./package-zod-consumer-smoke.mjs";

// Run npm through the current Node executable and its bundled npm-cli.js.
// Spawning "npm.cmd" directly throws EINVAL on newer Node/Windows combos, and
// a bare "npm" is not resolvable via spawnSync on Windows without a shell.
const npmCli = join(dirname(process.execPath), "node_modules", "npm", "bin", "npm-cli.js");
function runNpm(args, options = {}) {
  if (existsSync(npmCli)) {
    return spawnSync(process.execPath, [npmCli, ...args], { encoding: "utf8", ...options });
  }
  return spawnSync(process.platform === "win32" ? "npm.cmd" : "npm", args, { encoding: "utf8", ...options });
}
const workDir = mkdtempSync(join(tmpdir(), "hermes-live-package-smoke-"));
const cacheDir = join(workDir, "npm-cache");
const installDir = join(workDir, "install");
mkdirSync(cacheDir, { recursive: true });
mkdirSync(installDir, { recursive: true });

try {
  const result = runNpm(["pack", "--json", "--pack-destination", workDir], {
    env: { ...process.env, npm_config_cache: cacheDir, NPM_CONFIG_CACHE: cacheDir },
  });

  if (result.status !== 0) {
    throw new Error(`npm pack failed with status ${result.status ?? "null"}\n${result.stdout}\n${result.stderr}`);
  }

  const pack = parsePackJson(result.stdout);
  const packageJson = JSON.parse(readFileSync("package.json", "utf8"));
  const packageLock = JSON.parse(readFileSync("package-lock.json", "utf8"));
  const cliSource = readFileSync("dist/cli.js", "utf8");
  const files = new Set(pack.files.map((file) => file.path));

  if (packageJson.bin?.["hermes-live"] !== "dist/cli.js") {
    throw new Error('Package bin must expose "hermes-live" at dist/cli.js.');
  }
  if (
    packageLock.name !== packageJson.name ||
    packageLock.version !== packageJson.version ||
    packageLock.packages?.[""]?.name !== packageJson.name ||
    packageLock.packages?.[""]?.version !== packageJson.version ||
    packageLock.packages?.[""]?.bin?.["hermes-live"] !== packageJson.bin["hermes-live"]
  ) {
    throw new Error("package-lock.json root package metadata does not match package.json.");
  }
  if (!cliSource.startsWith("#!/usr/bin/env node\n")) {
    throw new Error("dist/cli.js must keep its node shebang.");
  }

  const required = [
    "package.json",
    "README.md",
    "LICENSE",
    ".env.example",
    "assets/huggingface-realtime-entry.py",
    "assets/live-voice-desktop.jpg",
    "dist/index.js",
    "dist/cli.js",
    "clients/browser/hermes-live-client.js",
    "clients/browser/hermes-live-client.d.ts",
    "clients/browser/mic-worklet.js",
    "docs/architecture.md",
    "docs/background-tasks.md",
    "docs/client-protocol.md",
    "docs/security.md",
    "docs/setup.md",
    "docs/ui-integration.md",
    "examples/docker-compose.yml",
    "examples/nginx.conf",
    "plugins/live-voice/plugin.yaml",
    "plugins/live-voice/__init__.py",
    "plugins/live-voice/after-install.md",
    "plugins/live-voice/dashboard/manifest.json",
    "plugins/live-voice/dashboard/plugin_api.py",
    "plugins/live-voice/dashboard/dist/index.js",
    "plugins/live-voice/dashboard/dist/hermes-live-client.js",
    "plugins/live-voice/dashboard/dist/mic-worklet.js",
    "plugins/live-voice/desktop/plugin.js",
  ];

  const missing = required.filter((file) => !files.has(file));
  if (missing.length > 0) {
    throw new Error(`Package is missing required files:\n${missing.join("\n")}`);
  }

  const sourceOnly = [
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "assets/social-preview.png",
    "assets/social-preview.png",
    "docs/releasing.md",
  ].filter((file) => files.has(file));

  if (sourceOnly.length > 0) {
    throw new Error(`Package includes source-only project files:\n${sourceOnly.join("\n")}`);
  }

  const forbidden = pack.files
    .map((file) => file.path)
    .filter(
      (file) =>
        file.startsWith("node_modules/") ||
        file.startsWith("src/") ||
        file.startsWith("scripts/") ||
        file.startsWith("test/") ||
        (/(^|\/)\.[^/]+/.test(file) && file !== ".env.example") ||
        / \d+\.[^/]+$/.test(file) ||
        file.includes("__pycache__") ||
        file.endsWith(".pyc") ||
        file === ".env" ||
        file.endsWith(".tgz"),
    );

  if (forbidden.length > 0) {
    throw new Error(`Package includes forbidden files:\n${forbidden.join("\n")}`);
  }

  const tarball = join(workDir, pack.filename);
  checkZodConsumers({ tarball, workDir, cacheDir });
  const install = runNpm(["install", "--prefix", installDir, "--omit=dev", tarball], {
    env: { ...process.env, npm_config_cache: cacheDir, NPM_CONFIG_CACHE: cacheDir },
  });
  if (install.status !== 0) {
    throw new Error(`npm install of packed tarball failed with status ${install.status ?? "null"}\n${install.stdout}\n${install.stderr}`);
  }

  // npm creates a platform bin shim; assert it exists so the bin wiring is
  // still verified, but execute the CLI through node + its JS entry because
  // spawning a .cmd/.bin shim directly is not portable across Node versions.
  const bin = process.platform === "win32"
    ? join(installDir, "node_modules", ".bin", "hermes-live.cmd")
    : join(installDir, "node_modules", ".bin", "hermes-live");
  if (!existsSync(bin)) {
    throw new Error(`Installed package did not create the hermes-live bin shim at ${bin}.`);
  }
  const cliEntry = join(installDir, "node_modules", packageJson.name, "dist", "cli.js");
  if (!existsSync(cliEntry)) {
    throw new Error(`Installed package is missing its CLI entry at ${cliEntry}.`);
  }
  const runInstalledCli = (args, options = {}) => spawnSync(
    process.execPath,
    [cliEntry, ...args],
    { encoding: "utf8", ...options },
  );
  const help = runInstalledCli(["--help"], {
    env: {
      ...process.env,
      HERMES_LIVE_PROVIDER: "mock",
    },
  });
  if (
    help.status !== 0 ||
    !help.stdout.includes("hermes-live") ||
    !help.stdout.includes("terminal") ||
    !help.stdout.includes("setup") ||
    !help.stdout.includes("doctor") ||
    !help.stdout.includes("diagnostics") ||
    !help.stdout.includes("upgrade") ||
    !help.stdout.includes("service") ||
    !help.stdout.includes("provider-smoke") ||
    !help.stdout.includes("launch-check") ||
    !help.stdout.includes("Hermes Market") ||
    !help.stdout.includes("setup --help") ||
    help.stdout.includes("Required environment:") ||
    help.stdout.includes("HERMES_AGENT_API_SERVER_KEY")
  ) {
    throw new Error(`Installed CLI help failed with status ${help.status ?? "null"}\n${help.stdout}\n${help.stderr}`);
  }

  const version = runInstalledCli(["--version"]);
  if (version.status !== 0 || version.stdout.trim() !== packageJson.version) {
    throw new Error(
      `Installed CLI version failed with status ${version.status ?? "null"}; expected ${packageJson.version}.\n${version.stdout}\n${version.stderr}`,
    );
  }

  // The activation smoke drives `setup`/`doctor` against a fake Hermes command
  // that is a POSIX shebang script. Windows cannot spawn shebang/.cmd targets
  // with shell:false (the product's runCommand), and this step has only ever
  // run in the Linux CI job, so skip it there instead of failing the whole
  // package check. Everything above still verifies the packed install.
  if (process.platform === "win32") {
    console.log("Packed activation smoke skipped on Windows (needs a POSIX-launchable Hermes command).");
  } else {
    const activation = spawnSync(process.execPath, [
      "scripts/packed-activation-smoke.mjs",
      cliEntry,
      workDir,
      packageJson.version,
    ], {
      encoding: "utf8",
      env: { ...process.env, npm_config_cache: cacheDir, NPM_CONFIG_CACHE: cacheDir },
    });
    if (activation.status !== 0) {
      throw new Error(`Installed activation smoke failed with status ${activation.status ?? "null"}\n${activation.stdout}\n${activation.stderr}`);
    }
    process.stdout.write(activation.stdout);
  }

  const hermesPluginsDir = join(workDir, "hermes-plugins");
  mkdirSync(hermesPluginsDir, { recursive: true });
  const pluginInstall = runInstalledCli(["plugin", "install", "--dir", hermesPluginsDir], {
    env: { ...process.env, HERMES_LIVE_PROVIDER: "mock" },
  });
  if (pluginInstall.status !== 0) {
    throw new Error(`Installed CLI plugin install failed with status ${pluginInstall.status ?? "null"}\n${pluginInstall.stdout}\n${pluginInstall.stderr}`);
  }
  const pluginInstallReport = JSON.parse(pluginInstall.stdout);
  if (!pluginInstallReport.installed || !pluginInstallReport.manifestFound) {
    throw new Error(`Installed CLI plugin install returned an invalid report:\n${pluginInstall.stdout}`);
  }
  if (!existsSync(join(hermesPluginsDir, "live-voice", "plugin.yaml"))) {
    throw new Error("Installed CLI plugin install did not write plugin.yaml.");
  }
  for (const relative of [
    "dashboard/manifest.json",
    "dashboard/plugin_api.py",
    "dashboard/dist/index.js",
    "desktop/plugin.js",
  ]) {
    if (!existsSync(join(hermesPluginsDir, "live-voice", relative))) {
      throw new Error(`Installed CLI plugin install did not write ${relative}.`);
    }
  }

  const installedPluginYaml = readFileSync(join(hermesPluginsDir, "live-voice", "plugin.yaml"), "utf8");
  const installedPluginVersion = /^version:[ \t]*([^\s#]+)/mu.exec(installedPluginYaml)?.[1];
  if (installedPluginVersion !== packageJson.version) {
    throw new Error(
      `Installed plugin version mismatch: expected ${packageJson.version}, got ${installedPluginVersion ?? "missing"}.`,
    );
  }
  const installedDashboardManifest = JSON.parse(
    readFileSync(join(hermesPluginsDir, "live-voice", "dashboard", "manifest.json"), "utf8"),
  );
  if (installedDashboardManifest.version !== packageJson.version) {
    throw new Error(
      `Installed Dashboard plugin version mismatch: expected ${packageJson.version}, got ${String(installedDashboardManifest.version)}.`,
    );
  }

  const imported = spawnSync(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      [
        `const m = await import(${JSON.stringify(packageJson.name)});`,
        "const required = ['startServer','loadConfig','assertRuntimeConfig','assertHermesApiConfig','assertRealtimeProviderConfig','assertGatewayExposureConfig','realtimeProviderConfigured','buildReadinessReport','runLiveProviderSmoke','HermesClient','HuggingFaceRealtimeAdapter','OpenAIRealtimeAdapter','GeminiLiveAdapter','parseClientMessage','parseHermesVersion','classifyHermesVersion'];",
        "const missing = required.filter((name) => typeof m[name] !== 'function');",
        "if (missing.length) { console.error('Missing exports: ' + missing.join(',')); process.exit(1); }",
        "if (m.HERMES_COMPATIBILITY?.testedVersion !== '1.1.0') { console.error('Missing compatibility metadata'); process.exit(1); }",
      ].join(" "),
    ],
    {
      cwd: installDir,
      encoding: "utf8",
    },
  );
  if (imported.status !== 0) {
    throw new Error(`Installed package import failed with status ${imported.status ?? "null"}\n${imported.stdout}\n${imported.stderr}`);
  }

  const browserImported = spawnSync(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      [
        `const m = await import(${JSON.stringify(`${packageJson.name}/browser`)});`,
        "const required = ['HermesLiveClient','HermesLiveAudio','buildGatewayWebSocketUrl','validateServerMessage'];",
        "const missing = required.filter((name) => typeof m[name] !== 'function');",
        "if (missing.length) { console.error('Missing browser exports: ' + missing.join(',')); process.exit(1); }",
        "if (Object.keys(m).some((name) => name.includes('OpenAI') || name.includes('Gemini'))) process.exit(2);",
      ].join(" "),
    ],
    { cwd: installDir, encoding: "utf8" },
  );
  if (browserImported.status !== 0) {
    throw new Error(
      `Installed browser import failed with status ${browserImported.status ?? "null"}\n${browserImported.stdout}\n${browserImported.stderr}`,
    );
  }

  console.log(`Package smoke ok: ${pack.entryCount} files, ${pack.filename}, install and CLI verified`);
} finally {
  rmSync(workDir, { recursive: true, force: true });
}

function parsePackJson(stdout) {
  const start = stdout.lastIndexOf("\n[");
  const jsonText = (start >= 0 ? stdout.slice(start + 1) : stdout).trim();
  const parsed = JSON.parse(jsonText);
  if (!Array.isArray(parsed) || parsed.length !== 1) {
    throw new Error(`Unexpected npm pack JSON output:\n${jsonText}`);
  }
  return parsed[0];
}
