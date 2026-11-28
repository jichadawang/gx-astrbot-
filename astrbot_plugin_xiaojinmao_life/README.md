# 小金毛的生活（astrbot_plugin_xiaojinmao_life）

一句话：让陪伴机器人有自己的生活——作息、日程、社交、延迟回复，聊天时能体现它在干什么、今天有什么安排。

## 能干什么

- **作息与日程**：机器人有睡觉、午睡、外出、学习等时段，忙的时候先自然收尾再进忙碌状态。
- **延迟回复**：忙碌时把消息攒着，到点（睡醒/忙完）统一一起回，不再秒回。
- **主动关怀**：空闲时主动找主人冒泡；连续没回会换成温柔关怀。
- **生活注入**：聊天时把当前活动、今日安排、天气、约定注入上下文，让它的话体现自己的生活。
- **其他**：约会/日程管理、抖音浏览、相机联动、分享经历。

## 安装

1. 把整个文件夹放到 AstrBot 的 `data/plugins/` 下。
2. 重启 AstrBot。

## 配置

- `_conf_schema.json` 是配置模板（AstrBot WebUI 里可改）：
  - `weather_location` / `weather_latitude` / `weather_longitude`：天气查询用的城市与坐标，**请填自己的城市**；留空或经纬度为 0 时天气功能停用，不会联网查询。
  - `weather_proxy`：天气备用代理，留空只用直连。
  - `enable_life_inject`：是否注入当前活动与今日安排。
  - `enable_delayed_reply`：是否启用延迟回复（关掉则永远秒回）。
  - `enable_proactive`：是否主动找主人冒泡。
  - `special_pct`：每天触发特殊日（感冒/出去玩一整天等）的概率。
- 代码里 `OWNER_UIDS`、`qq == ...` 等判断用的 QQ 号**已换成占位符，请改成你自己的 QQ 号**。

## 注意

- **依赖自定义 AstrBot 核心模块**：本插件引用了 `astrbot.core.utils` 下的自定义模块（`xiaojinmao_context_sanitizer`、`xiaojinmao_llm_ledger`、`xiaojinmao_attention`、`xiaojinmao_world_contract`、`outbound_boundary`、`turn_coordinator`、`reliable_delivery`）。原版 AstrBot 没有这些模块，直接装会报导入错误。需要把这些核心补丁一起移植，或把相关引用改成可选。
- 本插件深度绑定一套“机器人有生活”的设定（作息、QQ、天气、抖音浏览），拿去用之前建议先读一遍 `_conf_schema.json` 和 `main.py` 开头的配置。
