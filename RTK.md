# RTK - Rust Token Killer (Codex CLI)

**Usage**: Token-optimized CLI proxy for external shell commands.

## Rule

Prefix external CLI commands with `rtk` when supported. Do not prefix shell
builtins (`cd`, `export`, `source`) or shell control keywords; prefix the
external commands inside them when supported.

Examples:

```bash
rtk git status
rtk uv run pytest -q
rtk uv run ruff check app commands tests
```

## Meta Commands

```bash
rtk gain            # Token savings analytics
rtk gain --history  # Recent command savings history
rtk proxy <cmd>     # Run raw command without filtering
```

## Verification

```bash
rtk --version
rtk gain
which rtk
```
