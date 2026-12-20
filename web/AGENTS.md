# AGENTS.md

Project-specific guidance for AI coding agents.

## Astryx 本地编码质量约束

1. **先查后写**：新建页面或使用不熟悉的组件前，先运行 `pnpm exec astryx build "<场景>"`、`pnpm exec astryx component <Name>` 或 `pnpm exec astryx template <name> --skeleton`，禁止凭记忆猜测 props。
2. **禁止硬编码色值**：业务样式统一消费 Astryx 主题 CSS 变量（`--color-*`、`--radius-*`）或 `neutralPalettes`，禁止散落十六进制色值。
3. **禁止侵入式样式覆盖**：只通过 `xstyle`、`containerXstyle`、`controlXstyle` 或 `defineTheme` 扩展外观；禁止用 `!important` 或依赖内部私有 DOM 结构覆盖样式，深度定制必须使用 `pnpm exec astryx swizzle <Component>`。
4. **避免重复引入主题资源**：通过 `astryx theme add` 生成的模块已自带 `theme.css` 与 `fonts.css`，禁止在全局样式表中重复 `@import`。
5. **完工必检**：每次 UI 改动完成后必须执行 `pnpm run check`（类型检查 + `astryx doctor --built .`），全部通过后再交付。


