# 小金毛统一记忆（astrbot_plugin_xiaojinmao_memory）

一句话：给陪伴型机器人用的统一记忆中枢——跨主人即时共享、长期档案、情景记忆与主动分享话题。

## 能干什么

- **统一记忆**：QQ 与抖音两个平台共用同一份记忆，按人算、不按平台算。
- **混合检索**：向量 + 图 + BM25 混合检索，附因果回想（事情的前因后果）。
- **情景记忆**：按场景组织记忆，支持主动分享话题（想起以前的事可以主动提起）。
- **管理接口**：`/lmem status` 等命令查看记忆状态、重建索引、清理。

## 安装

1. 把整个文件夹放到 AstrBot 的 `data/plugins/` 下。
2. 装依赖：`pip install -r requirements.txt`（faiss-cpu、networkx、jieba、pytz、aiofiles、aiosqlite）。
3. 重启 AstrBot。

## 配置

- `settings.py` 里有默认配置：`admin_id`、用户映射（QQ 号 → 昵称）。**发布时已把真实 QQ 号换成占位符，请改成你自己的 QQ 号。**
- 记忆数据存在插件数据目录的数据库里（对话、向量、图），首次运行自动创建。

## 注意

- **依赖自定义 AstrBot 核心模块**：本插件引用了 `astrbot.core.utils` 下的自定义模块（`xiaojinmao_llm_ledger`、`xiaojinmao_context_sanitizer`、`xiaojinmao_world_contract`）。原版 AstrBot 没有这些模块，直接装会报导入错误。需要把这些核心补丁一起移植，或把相关引用改成可选。
- **许可证**：本插件基于 LivingMemory 2.3.2 改编，遵循 GNU Affero General Public License v3.0（见 `LICENSE`）。原项目：https://github.com/lxfight-s-Astrbot-Plugins/astrbot_plugin_livingmemory
