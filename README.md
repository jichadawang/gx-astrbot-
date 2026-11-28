# gx 的 AstrBot 插件

这是我自用的 AstrBot 插件合集，给陪伴型机器人（小金毛）写的。觉得有价值的 5 个挑出来分享，别人也可以拿去改着用。

## 插件一览

| 插件 | 一句话 |
| --- | --- |
| `astrbot_plugin_xiaojinmao_memory` | 统一记忆中枢：跨平台共享、长期档案、情景记忆与主动分享话题（向量+图+BM25 混合检索） |
| `astrbot_plugin_xiaojinmao_life` | 机器人的生活：作息、日程、社交、延迟回复，让陪伴更真实立体 |
| `astrbot_plugin_kaoyan_math` | 考研数学学习陪练：私聊发题图自动进学习模式，看图→定位考点→模板四段式解题 |
| `astrbot_plugin_relay` | 转告回声：跨会话双向转告，按真实时序合并汇报 |
| `astrbot_plugin_xiaojinmao_behavior` | 说话习惯学习：自动挖掘主人的独特表达（黑话/口头禅），按语境理解与借用 |

## 安装

1. 把想要的插件文件夹复制到 AstrBot 的 `data/plugins/` 下。
2. 有 `requirements.txt` 的先装依赖（目前只有 memory 有：`pip install -r requirements.txt`）。
3. 重启 AstrBot。
4. 按各插件 README 里的“配置”一节，把占位符（QQ 号、城市、模型、推送 key 等）换成你自己的。

## 重要提醒：核心补丁依赖

除 `kaoyan_math` 外，其余 4 个插件都引用了我改过的 AstrBot 核心模块（`astrbot/core/utils/` 下的 `xiaojinmao_*`、`reliable_delivery`、`turn_coordinator`、`outbound_boundary` 等），**原版 AstrBot 上直接装会报导入错误**。

- 想直接用的：先看各插件 README 里的“注意”一节，里面写了具体依赖了哪些核心模块；可以把这些核心补丁一起移植，或把相关引用改成可选（降级）。
- `kaoyan_math` 只用 AstrBot 标准接口，原版 AstrBot 上就能装。

## 隐私

发布前已做脱敏：真实 QQ 号、真实姓名、推送 key、天气位置默认值已换成占位符或清空；`.bak` 备份、`__pycache__`、数据库、日志与插件数据目录（`plugin_data`，含对话记录、口味档案、作息数据）均未发布。`behavior` 的真实对话示例库（15MB）也未发布，只留了一个格式模板 `examples.example.json`。

## 许可证

- `astrbot_plugin_xiaojinmao_memory` 基于 LivingMemory 2.3.2 改编，遵循 GNU Affero General Public License v3.0（见该插件目录下的 `LICENSE` 与 `NOTICE`）。
- 其余插件暂未单独声明许可证，按现状分享。
