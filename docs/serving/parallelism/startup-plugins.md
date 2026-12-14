# Plugin registration at startup

All launchers use the same plugin discovery and registration lifecycle before
argument parsing. Plugins publish schemas, model profiles, reporter callbacks,
and execution references once. Ranks resolve model and kernel implementations
during initialization; the launcher can prepare metrics without importing model
code.

For more information about the lifecycle, see [plugin
registration](../../design/plugin-registration.md).
