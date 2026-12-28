// Keep the suite hermetic: an ambient HERMES_HOME (set on a user's machine so
// Hermes knows its profile directory) must not redirect the CLI's managed
// config or task-state paths at real files while tests pass their own `home`.
delete process.env.HERMES_HOME;
delete process.env.HERMES_LIVE_CONFIG_FILE;
