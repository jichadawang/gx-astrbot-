# 小金毛行为引擎（astrbot_plugin_xiaojinmao_behavior）

一句话：让陪伴机器人学会主人的说话习惯——自动挖掘独特表达（黑话/口头禅），聊天时按语境理解、按需借用；同时管防重复与每周自评。

## 能干什么

- **说话习惯学习**：统计用户常说的短语，每 6 小时用 LLM 挖掘一次，判断哪些是真正的独特表达（语义偏移 + 至少两条证据 + 高置信度才收录），不是普通寒暄。
- **黑话注入**：当前消息命中已学到的习惯时，把解释注入 LLM 上下文，让机器人听懂意思和气氛；只有语境真的合适、像它自己会说出口时才顺手借用，不硬学。
- **防重复**：最近连续回复开头相似时，注入提示换个起手式。
- **每周自评**：LLM 扫一周的使用记录，判断习惯用得对不对（用对/用太多/用错），自动调整（保留/弱化/移除）。
- **手动记录**：LLM 工具 `record_daily_expression`，用户明确说明某个表达的意思时直接记录。
- **新习惯提醒**：学到新习惯时发 Bark 推送通知主人。

## 安装

1. 把整个文件夹放到 AstrBot 的 `data/plugins/` 下。
2. 重启 AstrBot。

## 配置

- `main.py` 开头的常量：
  - `GONGXIAN_QQ` / `JINGYI_QQ`：两位主人的 QQ 号。**发布时已换成占位符，请改成你自己的 QQ 号。**
  - `MINING_MODEL`：挖掘用的模型 provider ID（默认是一个 Bedrock 模型，请改成你自己的模型）。
  - `BARK_KEY`：Bark 推送的设备 key，**请在环境变量 `XIAOJINMAO_BARK_KEY` 里配置，不要硬编码**（发布时已改成读环境变量）。
  - `BARK_PROXY_URL`：Bark 推送走的代理，默认本机代理，可在环境变量 `XIAOJINMAO_BARK_PROXY` 里改。
- 习惯库存在插件数据目录的 `data.json`（`phrases`、`usage_log`），首次运行自动创建空库。
- `examples.example.json` 是场景示例库的格式模板（`id` / `user` / `bot` 回复列表），原 15MB 的真实对话示例库未随插件发布。

## 注意

- **依赖自定义 AstrBot 核心模块**：本插件引用了 `astrbot.core.utils.xiaojinmao_context_sanitizer`（模型视图清理）与 `astrbot.core.utils.xiaojinmao_model_routing`（表达模型路由）。原版 AstrBot 没有这两个模块，直接装会报导入错误。核心的习惯学习/注入功能不依赖这两个模块，可以把相关引用改成可选（缺失时降级为不清理视图），其余功能即可在原版 AstrBot 上运行。
- 本插件的目标是替代 self-learning（更轻、更准），但目前的挖掘质量依赖 LLM 的判断，置信度阈值（短句 0.95、长句 0.90）可按需调整。
