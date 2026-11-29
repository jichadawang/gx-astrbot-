# 小金毛统一记忆（astrbot_plugin_xiaojinmao_memory）

一句话：给陪伴型机器人用的统一记忆中枢——跨主人即时共享、长期档案、情景记忆与主动分享话题。

## 能干什么

- **统一记忆**：QQ 与抖音两个平台共用同一份记忆，按人算、不按平台算。
- **混合检索**：向量 + 图 + BM25 混合检索，附因果回想（事情的前因后果）。
- **情景记忆**：按场景组织记忆，支持主动分享话题（想起以前的事可以主动提起）。
- **管理接口**：`/memory status` 等命令查看记忆状态、重建索引、清理。

## 安装

1. 把整个文件夹放到 AstrBot 的 `data/plugins/` 下。
2. 装依赖：`pip install -r requirements.txt`（faiss-cpu、jieba、pytz、aiofiles、aiosqlite）。
3. 重启 AstrBot。

## 配置

- `settings.py` 里有默认配置：`admin_id`、用户映射（QQ 号 → 昵称）。**发布时已把真实 QQ 号换成占位符，请改成你自己的 QQ 号。**
- 记忆数据存在插件数据目录的数据库里（对话、向量、图），首次运行自动创建。

## 注意

- **原版 AstrBot 可用**：本插件在原版 AstrBot 上可以直接装（`_optional_core.py` 会在缺失自定义核心模块时自动降级）。记忆存储、检索、反思、情景记忆都正常工作；降级项：LLM 调用直接走模型（不记用量账本），历史/记忆文本不做清理（原样使用），世界契约校验逻辑不变。
- **许可证**：本插件基于 LivingMemory 2.3.2 改编，遵循 GNU Affero General Public License v3.0（见 `LICENSE`）。原项目：https://github.com/lxfight-s-Astrbot-Plugins/astrbot_plugin_livingmemory
