# 更新日志

公开插件的改动记录。每次改动同时更新生产和 GitHub，并在这里记一笔。

## 2026-11-29

- life：主动文案改写只剩称呼或招呼时直接拦截，不再发出（`rewrite_salutation_only`）。例如改写结果只剩“姐姐”时拦掉。
- behavior：弱化（weaken）分支打上 `eval_weakened` 标记；被弱化的说法在提示词里追加“（这个说法仅供理解，回复时不要主动借用。）”。

## 2026-11-28

- 插件精简：去掉确认无用的模块和文件，生产配置哈希未变。
- 首次公开：memory、life、kaoyan_math、relay、behavior 五个插件发布到 GitHub。
