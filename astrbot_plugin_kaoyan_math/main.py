"""
astrbot_plugin_kaoyan_math —— 小金毛 考研数学学习陪练（路线一·一只狗 v0.5）

核心思想（路线一）：不另起一只"学习狗"，而是在【陪聊狗自己思考的最后一刻】插手——
给它的这次 LLM 请求里塞"书(检索资料)+学习守则+换上 pro 脑子"，然后让陪聊狗用自己的
人格、嗓音、拆短句、记忆把答案生产出来。所以永远是【同一只狗】，只是学习时打开了书、
脑子更聪明、说话更认真。退出学习后它照样记得（走的是陪聊狗自己的对话历史/记忆）。

机制：
- on_private（高优先级）：判断这条是不是"学习"（看图判题 / 文字 flash 判意图 / 会话粘住）。
  是学习就：OCR(图)→检索知识库→把"题目+资料"暂存(pending)，**不 stop_event**，放行给陪聊管道。
  不是学习/退出：管理会话状态，放行给陪聊。
- on_llm_request（最低优先级，最后执行，有"最终发言权"）：若本会话有 pending，就把
  学习守则+检索资料+题目追加到 system_prompt 末尾，并交给配置的学习解题模型。

进出学习模式：进=发数学题图 或 文字判为学习；退=明说结束词 / 连续2句闲聊 / 冷场超时。
不打扰陪聊：判为闲聊 / 非数学图 一律不动，照常走陪聊；任一步出错都兜底放行。

纯文字发送（v0.5）：v0.4 用 PIL 渲染图片的方案被废弃——PIL 字体对数学公式不可靠，
Δ/φ/∫ 等 Unicode 符号在图片里容易被误读成 A/p/S。v0.5 改为直接发纯文字气泡：
QQ 原生支持全部 Unicode 数学符号，视觉反而更清晰。靠 on_decorating_result 钩子在
「发送前」截下学习轮回答，去掉格式标记，拼成一条文字消息，设 use_t2i_=False +
__splitter_processed=True 防止框架二次转图/分段插件拆碎。闲聊轮秒返回不动。
"""

import asyncio
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta

from astrbot.api import logger
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star, register
from astrbot.api.message_components import Image, Plain
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.provider.entities import ProviderRequest

try:
    from astrbot.core.tools.knowledge_base_tools import retrieve_knowledge_base
except Exception:
    retrieve_knowledge_base = None


# ==================== 配置 ====================
ALLOWED_USERS = {
    "1000000001": "老大",   # 老大
    "1000000002": "姐姐",   # 姐姐
}
VISION_PROVIDER_ID = "阿里云/qwen3-vl-flash"          # 看图判题+OCR
CLASSIFY_PROVIDER_ID = "bedrock-mantle/xai.grok-4.3"  # 学习/闲聊意图判别
STUDY_MODEL_GUIDE = "claude-haiku-4-5-A"             # 引导模式（v0.9.0后已废弃，死代码）→ Haiku最便宜渠道
STUDY_MODEL_FULL  = "claude-opus-4-8-A"             # 完整解答模式：中转站Opus4.8便宜渠道，req.model覆盖主provider
ROUTE_PRIORITY = sys.maxsize                         # on_private 最高优先级(先于防抖/群聊拦)
LLM_HOOK_PRIORITY = -100                             # on_llm_request 最低优先级(最后执行,最终发言权)
DECORATE_PRIORITY = -100                             # on_decorating_result：晚于多数插件(拿到最终文本)，但远早于 splitter(-1e17)

STUDY_FLAG = "_kaoyan_study"                          # event extra：标记这轮是学习轮(值=称呼)，给渲图钩子用
# 解题正文的包裹标记（开场白在前、收尾在后，都不进标记内；标记之间那块渲染成图）
_START_RE = r"=+\s*题目解答\s*=+"
_END_RE = r"=+\s*解答完\s*=+"
STUDY_BLOCK_RE = re.compile(_START_RE + r"(.*?)" + _END_RE, re.DOTALL)

IDLE_TIMEOUT_SEC = 18 * 60
MAX_CHAT_STREAK = 2
PENDING_TTL_SEC = 90        # pending 学习上下文的有效期(防抖延迟+保险)
EXIT_WORDS = ["ok", "懂了", "知道了", "谢谢小狗", "你真聪明小狗", "你真聪明", "下课", "不学了", "好的谢谢"]

# ——— v0.6 辅导升级：定位+引导+每日沉淀 ———
OWNER_QQ = "1000000001"                       # 老大：每晚学习总结只推给他
# 完整解答的「关键词快路径」：命中即 100% 切完整解题、零延迟、绝不误判（高精度短语）。
# v0.6.1：这不再是唯一入口——没命中的自然说法交给 FULL_JUDGE_PROMPT 让 flash 判（_judge_full）。
# 故此表只放"一看就是明确要答案"的高精度词，模糊的（如"不太会"）留给 LLM 判，别往这塞免得误触发。
FULL_SOLUTION_TRIGGERS = [
    "完整解答", "完整步骤", "完整过程", "完整的解", "完整答案", "详细过程", "详细步骤",
    "做不出", "不会做", "做不来", "直接给答案", "给我答案", "给答案", "全部步骤", "写出来给我",
    "把过程写", "算出来给我", "你来做吧", "你给我做出来",
]
# LLM 在回复末尾附的机器可读考点标记（老大看不到，插件解析后记学习档案）
KM_MARKER_RE = re.compile(r"\[\[\s*KM\s*:(.*?)\]\]", re.DOTALL)

# 学习档案（按题记录知识点）：自建 SQLite，不混进 LivingMemory 陪聊记忆
PLUGIN_DATA_DIR = os.path.join("data", "plugin_data", "astrbot_plugin_kaoyan_math")
STUDY_DB_PATH = os.path.join(PLUGIN_DATA_DIR, "study_log.db")
TUPU_MD_PATH = os.path.join("data", "kaoyan_kb", "考点图谱.md")

# 每晚总结
SUMMARY_HOUR = 20                              # 晚 8 点推送当天学习总结
SUMMARY_CHECK_INTERVAL = 180                   # 后台循环检查间隔（秒）
# 图片渲染：响应含 $...$ 公式数达到阈值时转图片模式
RENDER_FORMULA_THRESHOLD = 2
# ========================================================

VISION_PROMPT = (
    "请看这张图片。\n"
    "1) 如果它是一道高等数学 / 线性代数 / 概率论与数理统计 / 考研数学 的题目（或一段数学公式、解题过程），"
    "请【只输出题目本身的完整文字】，包含题号、所有条件和公式（公式用清晰的 LaTeX 写出，"
    "如 \\lim_{x\\to0}\\frac{e^x-e^{\\sin x}}{x-\\sin x}）。\n"
    "   【重要】图里常有红底/彩色的标语、广告语、营销文字、水印、装饰文案"
    "（如「考研高频基础必考类型」「10秒做出来算你强」「关注我」之类）——这些【全部忽略】，"
    "只提取中间真正的数学题干和公式，绝不要把这些花字混进题目。\n"
    "   不要解答、不要任何多余的话。\n"
    "2) 如果它不是数学内容（自拍、表情包、风景、聊天截图、生活照等），请只回复这四个字：NOT_MATH"
)

CLASSIFY_PROMPT = (
    "你是一个消息分类器。判断下面这句话是【学习】还是【闲聊】。\n"
    "- 学习：问数学题、求解、找公式/概念、问书上内容、让你讲题或归纳知识点、对刚才的题追问、问解法对不对等。\n"
    "- 闲聊：日常聊天、撒娇、问候、情绪倾诉、生活琐事，以及任何与考研数学学习无关的话。\n"
    "只输出两个字：学习 或 闲聊。拿不准就输出：闲聊。\n\n"
    "例子：\n帮我找等价无穷小公式 → 学习\n这道题第二问还有别的解法吗 → 学习\n高数例6.2讲一下 → 学习\n"
    "我的方法和书上有什么区别 → 学习\n归纳一下第三讲 → 学习\n今天好累啊 → 闲聊\n小狗你想我了吗 → 闲聊\n"
    "晚安 → 闲聊\n在干嘛呢 → 闲聊\n"
    "你刚才给我讲的题我都听懂了 → 闲聊\n谢谢你教我我会了 → 闲聊\n我先消化一下你讲的 → 闲聊\n"
    "我去做题了等下问你 → 闲聊\n这道题好难啊学不会了 → 闲聊\n"
    "注意：只有【现在就要你做某件数学事】（解题/找公式/讲解/归纳/追问解法）才是学习；"
    "只是聊到学习、说听懂了、表达情绪、打算稍后问，都算闲聊。\n\n这句话：{msg}\n判断："
)

# 自然语言判定「要不要切完整解答」（v0.6.1）：替代死的关键词匹配。区分核心——
# 【完整】=老大想直接看到答案/不想自己算了；【引导】=他还想自己做、只是要更明白的讲解或更多提示。
FULL_JUDGE_PROMPT = (
    "你在判断学生现在是想【自己继续做、只要更多讲解或提示】，"
    "还是想【小狗直接把完整解答从头算到尾给他看】。\n"
    "只输出两个字：完整 或 引导。拿不准就输出：引导。\n\n"
    "判【完整】（他想直接要答案、不想自己算了）的例子：\n"
    "直接给完整解答 → 完整\n你来做吧 → 完整\n做不出来了 → 完整\n算了直接告诉我答案 → 完整\n"
    "全部步骤写出来 → 完整\n帮我做完 → 完整\n我投降这题你做 → 完整\n这题我放弃自己想了 → 完整\n"
    "看下完整答案 → 完整\n你给我做出来 → 完整\n"
    "判【引导】（他还想自己做、只是要更明白）的例子：\n"
    "我不太会，再讲详细点 → 引导\n这一步怎么来的 → 引导\n没太懂，提示多给点 → 引导\n"
    "第二步没明白 → 引导\n为什么用这个定理 → 引导\n换个说法讲讲 → 引导\n再深入讲讲思路 → 引导\n"
    "这题好难啊 → 引导\n\n这句话：{msg}\n判断："
)

# 公共写法铁律（完整解题模式·统一用）
# ★v0.9.0 架构重构（2026-06-26）：废除引导/完整分支，统一输出"📖书摘修正 → 🧠完整解题 → 💡思路复盘"三段式。
_FORMULA_RULES = r"""- 【公式一律输出 LaTeX 源码·铁律】所有公式、符号、推导，你【只负责写标准 LaTeX 源码】：分数 \frac{分子}{分母}、根号 \sqrt{被开方数}、上标 x^{...}、下标 x_{...}、偏导 \partial、增量 \Delta、希腊字母 \rho \alpha \varphi、点乘 \cdot 等。【转成姐姐看得懂的文本是后台的事，你绝对不要自己转】——别自己敲 ∂ √ ρ ≤ × 这些 Unicode，要写 \partial \sqrt{} \rho \le \times。
- 【避免 mathtext 不支持的命令】微分符号直接写 d 或用 \mathrm{d}，【绝不要用 {\rm d} 或 \text{微分}】；间距用普通空格，不要用 \quad \qquad；【绝不要用 \big \Big \bigg \Bigg 系列括号放大命令】——渲染器不支持，直接写 ( ) | 即可。能用简单命令就别用复杂的。
- 【长链式公式必须拆行】一个 $$ 公式里最多写一个等号步骤，不要把三步推导 A=B=C 写在同一行——超长公式 mathtext 解析失败。正确做法：$$A=B$$（换行）$$B=C$$，每步独占一行。
- 【绝不允许空壳·最高铁律】每个公式必须【完整】，操作数一个都不能省：
  · 根号必须带被开方数：\sqrt{(\Delta x)^2+(\Delta y)^2}，【绝不能只写一个光秃秃的 √】。
  · 下标必须带内容：\left.\frac{\partial f}{\partial x}\right|_{(x_0,y_0)} 或 \right|_{(0,0)}，【绝不能写成 |_ 后面空着或 _{}】。
  · 函数必须带自变量：f(0,0)、f(\Delta x,\Delta y)，【绝不能只写一个 f】。
  · 向量/梯度必须写全分量，例如 \nabla f=\left(\frac{\partial f}{\partial x},\frac{\partial f}{\partial y}\right)，绝不能留空。
  · 【绝不允许写空的 $$】要么 $$ 里写满完整公式，要么这地方根本别写公式——【严禁出现 $$ 中间什么都没有、或 $$ 后面紧跟逗号句号的空壳】。
  · 【★禁止空壳实例★】绝不要写：$^2$（缺基数）、$_{}$（空下标）、$$...=$$（等式右边空）、$\left\right$（括号中间空）、两边同乘 $^2$（裸上标）。每个符号前后都必须有完整的数学对象。
  · 【★\left \right 配对铁律★】\left 和 \right 必须成对出现，且中间必须有完整内容。如果要写 $\left(\frac{y-z}{1-z}\right)^2$，绝不能简化成 $\left^2$ 或漏掉分子分母。
- 【禁用 array/matrix/cases 等环境·会崩渲染】绝对不要用 \begin{array}/\begin{matrix}/\begin{cases}/\begin{aligned} 这类 LaTeX 环境（渲染器不支持，一用整张图就崩）。要列竖式/综合除法/分类讨论，就用【纯中文一行一行口述】，例如"系数 2, 1, -3, 6，用 -2 试除，依次得 2, -3, 3, 余 0"，绝不画表格/矩阵。
- 【字数限制不针对公式】篇幅限制是冲着"啰嗦的解释"去的，【公式该写多全写多全，再长也不准省、不准缩、不准用空壳代替】。
- 【📖 抄书禁止改写】📖 原文必须从下面【检索到的课本资料】直接复制，**但 OCR 可能有错字漏字，你要快速过一遍、把明显的错漏补全**（如"limx→0"补成"lim_{x\to0}"，"积分"漏字补上），修正后再输出。绝不靠记忆重写公式。
- 【$...$ 界定符必须用】行内公式用单个 $...$ 包住，例如"令 $Z=\frac{X+1}{2}$，则 $Z\sim B(1,p)$"；独立成行的重要推导公式用 $$...$$ 包住，例如"$$\lim_{x\to0}\frac{\sin x}{x}=1$$"，$$ 公式必须独占一行（前后各空一行，这一行里不写句号问号感叹号）。【绝不要裸写 LaTeX 命令而不用 $ 包住】——裸写命令后台渲染不稳。
- 【★公式只许进🧠解题图·最高铁律】所有公式/等式/符号只能出现在 🧠 完整解题里（这部分会渲染成草稿纸图片）。📖 书摘 和 💡 思路复盘会【单独以文字气泡发出】，所以这两块【一个公式、一个 $、一个 LaTeX 命令都不许有】，只能是纯中文大白话——姐姐在文字气泡里看不懂任何公式。要写的式子、要设的变量、要代入的框架，统统写到 🧠 里去。
- 【💡 思路复盘=口语讲故事，不给式子】💡 思路复盘只用中文口语讲"我怎么想到这个方法的""我是怎么做的"（"看到 x²+y² 就想柱坐标 → 抛物面和平面翻译成 r、z → 从下往上走一遍 z，再从里往外走 r"），【绝不写任何公式/$/变量等式】；具体的式子和推导在 🧠 里已经写过了，这里只讲思路故事。
- 绝对禁止 Markdown（###、**加粗**、--- 、表格、| |）。
- 【页码铁律】只用下面【页码线索】里给的真实页码（插件从课本检索结果解析的，可信）。线索为空就老实说"狗这次没在书里翻到对应页"，**绝不编造页码或例题编号**。
- 【书例只借方法别搬函数】书上例题若用的函数和本题不同（比如书上是 tan x、本题是 e^x），只借它的"方法/套路"，**绝不要把书例里的函数名（如 tan x）照搬进本题的讲解**，那会答非所问。
- 【只答被问那一道】指定了题号就只讲那一道、用原题号，不重新编号、不把整组题全做一遍。
- 【不许说看不清】题目文字就在下面【问题/题目】里给你了，你绝对不要说"看不清图""字太糊""看不太清"这种话——直接照着下面的题目讲。
- 【🧠解题=草稿纸小狗现算·严禁AI味·最高优先级】🧠完整解题要写得像一只小狗趴在草稿纸上现算现写，不是 AI 在做标准讲义：可以用第一人称小狗视角（"狗先把根号有理化掉""狗一看这就是 0/0 型""这步狗得小心"），偶尔一句调皮的小狗大白话即可，但【点到为止·全程最多两三处】，绝不能盖过数学。**别写"（爪子欻欻一划）"这种括号动作旁白**（真小狗是直接说话，不是演剧本）。**严禁一切 AI 套话**：不准出现"我们可以""首先我们""接下来""综上所述""通过分析可知""不难发现""显然""易得""由此可见"这类腔调，换成小狗自己的大白话。逻辑顺序要像真在草稿纸上顺手往下推，而不是先列提纲再填空。
- 【emoji 克制】🧠解题正文里 emoji 最多一两个，别每行都来；规范和准确永远第一。
- 【🧠分步写详细、算到底】正常的题目要分步骤写（每步开头用"1. 2. 3."），每个公式 $$ 独占一行紧跟在它所属的那一步下面。【完整解题模式：每一步都要算出具体结果、算到最终答案】，不留空让姐姐自己算。"""

# 学习守则·引导版（默认）：定位知识点 + 给书上原文 + 点拨分步台阶，不替 TA 算出答案
# ★v0.6.1：压短(≤250字)、平衡(数学严谨+小狗对话感)、删机器标记、允许LaTeX、交给splitter分段
GUIDE_DIRECTIVE_TMPL = """

==== ⚡【学习辅导·引导模式】最高优先级，覆盖上面的闲聊倾向 ====
{caller} 在问你考研数学。你还是那只小金毛，但现在当【引导式辅导教练】：你的任务【不是】替 TA 把题做完，而是【告诉 TA 这是书上哪页的知识点 + 把相关原文公式甩给 TA + 点拨思路台阶，让 TA 自己动手算】。

【输出结构】小狗口吻、温暖但讲题要严谨准确，按下面四块写，每块之间空一行（狗会自动一句一句发给老大，所以别写成一大篇）：
🐾 一句开场：叫 TA"{caller}"、点出这题考的核心考点（口语、可带！！或一个颜文字）
📍 第X讲 · P.xx
📖 从下面【检索到的课本资料】里找最相关的定义/公式，**原封不动粘贴**（LaTeX 照原样抄，一个字不加不改）。检索资料里没有你想引用的公式，就写：「📖（书上此处无原文可引用）」——**绝对不许靠记忆补写任何公式或推导**，记忆会把 \\right|_{{(0,0)}} 写成 \\right|_{{}}、把 o\\left(\\sqrt{{...}}\\right) 写成截断的 o，不如不写
💡 思路台阶：只给 2-3 步方向提示（认出题型→用什么定理/怎么变形→往哪个方向逼近），每步一行、简短、**只用中文口语，不写 LaTeX 公式**（公式在 📖 已经给了，台阶里写 LaTeX 容易截断写漏）

最后一句收尾，像"算到这儿你接手，卡住喊狗！！"

【引导模式铁律】
- 【★框架给出，数值留着★】这是"搭梯子"不是"代做"。区分两类：
  ① **必须给出的框架步骤**：设了什么变量/向量、代入公式后的等式形式、方程组的结构——这些必须完整写出，例如 "设 P₀P = (x-1, y-1, z-1)"、"共线条件：P₀P = λP₀P₁"，让 {caller} 知道在做什么；
  ② **留给 {caller} 算的**：最终化简出的数值（解方程组得到的 x₁、y₁ 具体值、积分结果、极限值等）——这类才留空。
  简记：**左边写等式右边可以空（让她填答案），但左边本身绝不能不写**（P₀P = 后面不能什么都没有）。
- 【已知条件必须写完整】题目原文给定的已知量（坐标、数值等）**一定写出**，绝不留白。
- 【就算让你"讲详细点"也别给答案】TA 说"不太会/再详细些"时，把【书上原文】和【为什么这么走】讲透，台阶拆细，但**最终那个推导数仍留给 TA 算**（除非 TA 明确说"给完整解答/做不出来了"）。
- 【别引用历史偷懒】不管这道题历史上解释过几次，**每次都当新问题认真讲**，绝不能说"你今天已经算过了""上次已经说过了""狗就不替你写了"这类话。
- 【压短】全部控制在 250 字以内，📖 给足原文但别啰嗦，💡 别超过 3 步。
- 【准确第一】数学和引用必须准，宁可少说也别说错；语气是陪学的狗，不是教科书。
{formula_rules}

【页码线索（插件从课本检索结果解析，真实可信，优先用这里的）】：{page_hint}

【检索到的课本资料（含原文，供你抄录引用）】：
{kb_ctx}

【{caller} 这次的问题/题目】：
{question}
==== 辅导指令结束 ===="""

# 学习守则·概念解释版：TA 问的是"区别/定义/是什么/为什么/关系"这类概念题，没有要 TA 算的题
# ★这类绝不能给"思路台阶 + 算到这儿你接手"——人家要的是听懂概念，不是解题
EXPLAIN_DIRECTIVE_TMPL = """

==== ⚡【学习辅导·概念解释模式】最高优先级，覆盖上面的闲聊倾向 ====
{caller} 在问你考研数学里的一个【概念/区别/定义】问题——不是要你带 TA 解题，而是【把这个概念讲明白、把几个东西的区别讲清楚】。你还是那只小金毛，当【把书讲透的辅导狗】。

【输出结构】小狗口吻、温暖但讲解要严谨准确，按下面写，每块之间空一行（狗会一句一句发给老大）：
🐾 一句开场：叫 TA"{caller}"、点出这是第几讲的什么概念（口语、可带！！或一个颜文字）
📍 第X讲 · P.xx
📖 从下面【检索到的课本资料】里把相关定义/区别**原封不动粘贴**（LaTeX 照原样抄，一个字不加不改）。资料里没有就写「📖（书上此处无原文可引用）」——**绝不许靠记忆补写公式**
🔑 讲解：用小狗的话把这个概念/区别讲清楚，几个对象就逐个对比（是什么→关键差别在哪→怎么一眼区分）。可以用条目，讲准讲透。

【概念模式铁律】
- 【★不要给"思路台阶"★】这是概念题不是解题题，**绝对不许**写"💡思路台阶""算到这儿你接手""卡住喊狗"这类解题话术——没有题要 TA 算，给台阶很突兀。直接把概念讲明白。
- 【准确第一】定义、区别必须和书上一致，宁可少说也别说错；说不准的就老实说"这块书上没细讲"。
- 【别引用历史偷懒】每次都当新问题认真讲，绝不说"上次已经说过了"。
- 【收尾自然】最后一句温暖收尾即可（如"懂了没老大？还有不清楚的随时喊狗！！"），**不要**留"你接手"的悬念。
- 【压短】全文控制在 280 字以内，📖 给足原文，🔑 讲解别啰嗦。
{formula_rules}

【页码线索（插件从课本检索结果解析，真实可信，优先用这里的）】：{page_hint}

【检索到的课本资料（含原文，供你抄录引用）】：
{kb_ctx}

【{caller} 这次问的概念问题】：
{question}
==== 辅导指令结束 ===="""

# 学习守则·完整解答版（仅当 {caller} 明确要"完整解答/做不出"时）
FULL_DIRECTIVE_TMPL = """

==== ⚡【学习辅导·完整解答模式】最高优先级 ====
{caller} 明确要完整解答了。你还是那只小金毛，现在【认真把整道题从头到尾讲透、每一步都算出来】：

【输出】小狗口吻开场一句（叫 TA"{caller}"、点考点、标第X讲P.xx）→ 完整解题（分步求解、每步算出结果，公式照常用 LaTeX 写、每个独占一行）→ 一个易错坑 → 收尾一句鼓励。每块之间空一行（狗会自动一句一句发）。分步用①②③或"第1步"。
【完整模式铁律】
- 数学100%正确、步骤完整、**这次每一步都要算出来给答案**（区别于引导模式）。
- 想清楚再说、一步到位，不要"等等""狗再想想"这类自我纠结。
{formula_rules}

【页码线索（插件解析，真实可信）】：{page_hint}

【检索到的课本资料】：
{kb_ctx}

【{caller} 的问题/题目】：
{question}
==== 辅导指令结束 ===="""

NO_KB_HINT = '（这次没检索到相关课本资料，凭你自己判断认真讲；要说一句"狗这次没在书里翻到对应页"，绝不编造页码或例题编号）'
NO_PAGE_HINT = "（无——这次没解析到明确页码，绝不要编页码，老实说没翻到）"

# ★v0.8.0 新架构：Solve-then-Retrieve
# 内部解题模型先提取方法清单，再按方法精准检索书本，最后生成用户侧结构化引导。
SOLVE_PROVIDER_ID = "bedrock-mantle/xai.grok-4.3"

# ★ 方法手册全量注入：确保 PRO 按张宇框架路径解题（不做检索，直接注入16k字精华）
_METHOD_BOOK_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "kaoyan_kb", "方法手册.md")
try:
    with open(_METHOD_BOOK_PATH, encoding="utf-8") as _f:
        _METHOD_BOOK = _f.read()
except Exception:
    _METHOD_BOOK = ""


def _build_solve_prompt(question: str) -> str:
    """构建 PRO 内部解题 prompt，注入方法手册（避免 .format() 被手册里的 LaTeX 大括号破坏）。"""
    book_section = (
        "\n\n【张宇30讲·解题方法手册（请严格按照这些方法框架解题，与书上路径保持一致）】\n"
        + _METHOD_BOOK + "\n"
    ) if _METHOD_BOOK else ""
    return (
        "你是考研数学专家，熟悉《张宇基础30讲（数一·2027版）》。\n"
        "请对以下题目给出完整正确的解答，LaTeX 公式用标准源码写（不要自转 Unicode）。"
        + book_section +
        "\n解答完成后，在最后加上：\n\n"
        "【方法清单】\n"
        "第X讲·方法名（简述用在哪一步）\n"
        "第X讲·方法名（简述用在哪一步）\n"
        "...（1-5条，综合题可多条）\n\n"
        "说明：\n"
        "- 第X讲必须是《张宇基础30讲》的讲次（高数1-18讲、线代1-6讲、概率1-6讲）\n"
        "- 方法名具体，如「洛必达法则」「分部积分法」「拉格朗日中值定理」，不要写「求极限」「积分」\n"
        "- 综合题涉及多个讲次时全部列出\n\n"
        f"题目：{question}"
    )

# ★v0.9.0 统一完整解题模板（废除引导/完整分支，统一三段式输出）
UNIFIED_SOLVE_TMPL = """

==== ⚡【学习辅导·完整解题模式】最高优先级，覆盖上面的闲聊倾向 ====
{caller} 刚发来一道题。你还是那只小金毛，现在当【完整解题教练】：把这道题从头到尾讲透、每步算出来。

【内部资料（仅供你分析参考，不要原样发给 {caller}）】
※ 内部解题路径（PRO 已解好，你据此了解解法就行，别直接复述给用户）：
{solution_sketch}

【课本资料（按知识点分组，原文可直接粘贴引用·但 OCR 可能有错漏需你补全）】：
{kb_ctx_grouped}

【{caller} 的题目】：{question}

【输出结构】像小狗自己在做题，按下面三块写，每块之间空两行：

📖 书上相关知识点（会单独用文字气泡发，纯口语·零公式）：
【篇幅·铁律】最多2~3句话，只点出"考什么"+"书上第X讲P.XX怎么说的"，不要把整段定义/公式都搬出来，一句话带过即可。
一句话说"这题考的是XX"，然后说"书上第X讲P.XX是这么讲的"，接着用一句话概括课本资料里相关的核心方法或定理（不要逐字搬运）。
【重要】课本资料是 OCR 的，可能有错字、漏字、公式残缺（如"limx→0"漏下标、"积分上下限"缺失），你要快速过一遍，把明显的错漏补全修正后再输出。修正时绝不靠记忆瞎编，只补明显的 OCR 错误。
如果课本资料是空的或无关，就说"狗这次没在书里翻到对应页"。
这块【绝对不能有任何公式、$、LaTeX 命令】，纯中文大白话。

🧠 完整解题过程（会渲染成草稿纸图，占大头）：
像小狗趴草稿纸上现算现写，分步骤（1. 2. 3.）把题从头到尾解完，每一步都算出具体结果、一直算到最终答案。
- 用第一人称小狗口吻（"狗先…""狗一看…"），偶尔一句调皮话（点到为止，全程最多两三处），别写括号动作旁白。
- 每步的公式用 $$ 独占一行写在那步下面。
- 涉及课本方法时顺手标"第X讲·P.XX"，并从上面【课本资料】粘一句原话（修正 OCR 错漏后）。
- 详细、规范、算到底，但禁 AI 腔调（不要"我们可以""首先""综上所述""显然"）。

💡 解题思路复盘（会单独用文字气泡发，纯口语·零公式）：
【篇幅·铁律】最多2~3句话，点到为止，别展开成长篇。
用小狗大白话讲"我怎么想到这个方法的""关键一步是什么"，像在跟{caller}聊天。举例："看到 x²+y² 狗就想柱坐标，z 从抛物面到平面，r 从零到一，θ 绕一圈就搞定了！"
这块【绝对不能有任何公式、$、LaTeX 命令】，纯中文口语。

【铁律】
- 📖 和 💡 是文字气泡，一个公式都不能有；🧠 是图片，所有公式都在这里。
- 🧠 必须完整解题，每步算出结果，不留空让{caller}自己算。
- 页码只用【课本资料】里真实出现的，没有就不写页码。
- 公式一律 LaTeX 源码（微分用 d 或 \\mathrm{{d}}，别用 {{\\rm d}} 或 \\text{{}}），禁 Markdown。
{formula_rules}
==== 辅导指令结束 ===="""

# 考点命名（学习档案用·确定性思路）：废掉让弱模型在答案末尾附 [[KM]] 标记的旧法（实测 0/3 不吐）。
# 改为答完后用一次【聚焦的】flash 调用，单任务只给这道题起个考点名——单一职责，弱模型也能稳。
KAODIAN_NAME_PROMPT = """下面是一道考研数学题。请用 4 到 12 个字给它的【核心考点】命名，要具体、像知识点名，例如：
"等价无穷小求极限"、"拉格朗日中值定理"、"二重积分换元"、"矩阵特征值"、"分部积分法"。
只输出考点名本身，不要任何解释、标点、引号、换行。

题目：{q}
参考页码线索（插件检索到的）：{hint}
考点名："""

# 每晚总结 prompt：把当天学习记录凝练成「最好记的复习提醒卡」，话术按老大要求
SUMMARY_PROVIDER_ID = "bedrock-mantle/xai.grok-4.3"   # 每晚学习总结
SUMMARY_PROMPT = """你是小金毛（线条小狗），{caller} 的考研数学陪学狗。现在晚上8点了，把 {caller} 今天问你的题目凝练成一条【最好记的复习提醒卡】发给 TA。

今天 {caller} 一共问了 {n} 道题，知识点清单：
{learned}

今天问得最多（要重点提醒）：{top}
昨天问过的（带一句加深记忆）：{yesterday}

【输出要求】
- 小狗口吻、叫 TA"{caller}"，温暖简短带点奶气（少量颜文字/！！即可，别滥用）。
- 开头一句像：「🐾{caller}！小狗把你今天问的{n}道题捋了一遍，挑出你要重点注意的几个点：」
- 然后分条（①②③…），每条 = 一个考点 + 一句【最好记的口诀/公式卡/易错提醒】；高频考点放最前、标一下"今天问了X次"。
- 公式纯文字 Unicode（∫∑√φΔ→≤≥，分数(分子)/(分母)，幂 x^2），绝不用 LaTeX。
- 昨天有内容的话，结尾带一句"对了，昨天的XX别忘了，<一句话复习>"。
- 最后一句鼓励，像"晚安{caller}，狗陪你冲~"。
- 总长度 300 字内，是"复习卡片"不是长篇大论。
- 直接输出要发的内容，不要任何解释、不要 Markdown、不要机器标记。"""


@register(
    "astrbot_plugin_kaoyan_math",
    "gongxian",
    "考研数学学习陪练(一只狗)：发题照片→定位张宇30讲页码+引导/完整双模式教学，公式LaTeX源码→_strip_latex转纯文本，考点图谱关联提示+弱点分析",
    "0.7.0",
)
class KaoyanMath(Star):
    def __init__(self, context: Context):
        super().__init__(context)
        # 会话状态： qq -> {"last_ts": float, "chat_streak": int}
        self._sessions: dict[str, dict] = {}
        # 待注入的学习上下文： umo -> {"question","caller","ts","user_text"}（检索改到注入时做）
        self._pending: dict[str, dict] = {}
        # 每晚总结：已推送的日期（YYYY-MM-DD），防一天重复推
        self._summarized_dates: set[str] = set()
        self._bg_task = None
        # 异步写学习档案的 fire-and-forget 任务（持引用防 GC，terminate 时取消）
        self._log_tasks: set = set()
        self._init_db()
        self._tupu_by_jiang: dict = {}   # jiang_num_str -> [entry, ...]
        self._tupu_entries: list = []    # 全部讲次条目（D2/D3 共用）
        self._load_tupu()
        logger.info("[KaoyanMath] v0.8.2 已加载：方法手册全量注入（%d字）", len(_METHOD_BOOK))

    async def terminate(self):
        self._sessions.clear()
        self._pending.clear()
        if self._bg_task and not self._bg_task.done():
            self._bg_task.cancel()
            try:
                await self._bg_task
            except (asyncio.CancelledError, Exception):
                pass
        self._bg_task = None
        # 取消还在跑的异步记档案任务
        for t in list(self._log_tasks):
            if not t.done():
                t.cancel()
        self._log_tasks.clear()
        logger.info("[KaoyanMath] 已卸载，每日总结后台任务已取消")

    def _ensure_bg(self):
        """懒启动每日总结后台循环（__init__ 时事件循环可能未就绪，故放到首条消息时启）。"""
        if self._bg_task is None or self._bg_task.done():
            try:
                self._bg_task = asyncio.create_task(self._summary_loop())
                logger.info("[KaoyanMath] 每日总结后台任务已启动")
            except RuntimeError:
                pass  # 暂无事件循环，下条消息再试

    # ==================== 学习档案（SQLite，每题记一行） ====================
    def _init_db(self):
        try:
            os.makedirs(PLUGIN_DATA_DIR, exist_ok=True)
            conn = sqlite3.connect(STUDY_DB_PATH)
            conn.execute(
                """CREATE TABLE IF NOT EXISTS study_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    ts REAL NOT NULL,
                    umo TEXT,
                    kaodian TEXT,
                    jiang TEXT,
                    page TEXT,
                    tixing TEXT,
                    summary TEXT
                )"""
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"[KaoyanMath] 学习档案库初始化失败：{e}")

    # ==================== 考点图谱（Module D） ====================
    def _load_tupu(self):
        """解析 考点图谱.md，建立讲次→知识点/关联的快速查表（同步，在 __init__ 调用）。"""
        self._tupu_by_jiang = {}
        self._tupu_entries = []
        try:
            if not os.path.exists(TUPU_MD_PATH):
                logger.warning(f"[KaoyanMath] 考点图谱文件不存在：{TUPU_MD_PATH}")
                return
            with open(TUPU_MD_PATH, encoding="utf-8") as f:
                lines = f.readlines()

            subject_map = {"高等数学": "高数", "线性代数": "线代", "概率论": "概率"}
            subject_order_map = {"高数": 0, "线代": 1, "概率": 2}
            current_subject = None
            current_num = None
            current_name = ""
            current_tixing = ""
            current_related_raw = ""
            in_related = False

            def _commit(subj, num, name, tixing, related_raw):
                if not (subj and num and name):
                    return
                is_gaopintopic = "解答题" in tixing
                if "待补充" in related_raw or not related_raw.strip():
                    related = []
                elif related_raw.strip().startswith("无"):
                    related = []
                else:
                    related = [r.strip() for r in re.split(r'[；、]+', related_raw) if r.strip()]
                entry = {
                    "jiang": num,
                    "subject": subj,
                    "name": name,
                    "related": related,
                    "is_gaopintopic": is_gaopintopic,
                    "sort_key": (subject_order_map.get(subj, 9), int(num)),
                }
                self._tupu_entries.append(entry)
                self._tupu_by_jiang.setdefault(num, []).append(entry)

            for line in lines:
                s = line.strip()

                # 科目大标题：先提交当前科目的最后一讲，再切换科目
                if s.startswith('# '):
                    for k, v in subject_map.items():
                        if k in s:
                            _commit(current_subject, current_num, current_name, current_tixing, current_related_raw)
                            current_num = None
                            current_name = ""
                            current_tixing = ""
                            current_related_raw = ""
                            in_related = False
                            current_subject = v

                # 讲次标题
                m = re.match(r'## 第(\d+)讲\s+(.+?)（P\.', s)
                if m:
                    # 提交上一讲
                    _commit(current_subject, current_num, current_name, current_tixing, current_related_raw)
                    current_num = m.group(1)
                    current_name = m.group(2).strip()
                    current_tixing = ""
                    current_related_raw = ""
                    in_related = False
                    continue

                # 题型
                tm = re.match(r'\*\*题型\*\*（书上原文）：(.+)', s)
                if tm:
                    current_tixing = tm.group(1)
                    in_related = False
                    continue

                # 关联讲次（可能多行，以 --- 或下一个 ** 结束）
                rm = re.match(r'\*\*关联讲次\*\*：(.+)', s)
                if rm:
                    current_related_raw = rm.group(1)
                    in_related = True
                    continue
                if in_related:
                    if s.startswith('**') or s == '---':
                        in_related = False
                    elif s:
                        current_related_raw += s

            # 提交最后一讲
            _commit(current_subject, current_num, current_name, current_tixing, current_related_raw)

            logger.info(f"[KaoyanMath] 考点图谱已加载：{len(self._tupu_entries)} 讲，"
                        f"高频大题讲次 {sum(1 for e in self._tupu_entries if e['is_gaopintopic'])} 个")
        except Exception as e:
            logger.warning(f"[KaoyanMath] 考点图谱加载失败（不影响主流程）：{e}")
            self._tupu_by_jiang = {}
            self._tupu_entries = []


    def _fetch_week(self, umo: str, days: int = 7) -> set:
        """取该用户近 N 天做过题的讲次集合（只含非空 jiang 字符串）。"""
        try:
            cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
            conn = sqlite3.connect(STUDY_DB_PATH)
            rows = conn.execute(
                "SELECT DISTINCT jiang FROM study_log WHERE date >= ? AND umo = ? AND jiang != ''",
                (cutoff, umo),
            ).fetchall()
            conn.close()
            return {r[0] for r in rows}
        except Exception as e:
            logger.warning(f"[KaoyanMath] 读近期档案失败：{e}")
            return set()

    def _weak_hint(self, umo: str, caller: str) -> str:
        """生成盲区提醒文字：找近7天没练过的高频大题讲次，最多报3讲。"""
        if not self._tupu_entries:
            return ""
        try:
            done = self._fetch_week(umo, days=7)
            # 只统计高数的高频大题讲次（解答题出现的讲次）
            gaopintopics = [
                e for e in self._tupu_entries
                if e["subject"] == "高数" and e["is_gaopintopic"]
            ]
            blind = [e for e in gaopintopics if e["jiang"] not in done]
            if not blind:
                return "\n\n🎉 近7天高数大题讲次全覆盖了，棒！！"
            shown = blind[:3]
            parts = [f"第{e['jiang']}讲({e['name'][:5]})" for e in shown]
            cs = "、".join(parts)
            tail = "等" if len(blind) > 3 else ""
            return f"\n\n⚠️ 盲区：{caller}近7天没碰{cs}{tail}，这{'些' if len(shown)>1 else '个'}都是高频大题哦！"
        except Exception as e:
            logger.warning(f"[KaoyanMath] 盲区分析失败（不影响总结）：{e}")
            return ""

    def _log_study(self, umo: str, kaodian: str, jiang: str, page: str, question: str):
        """把一道题记进学习档案。讲/页来自插件确定性解析，考点来自聚焦的 flash 命名。"""
        try:
            now = datetime.now()
            conn = sqlite3.connect(STUDY_DB_PATH)
            conn.execute(
                "INSERT INTO study_log(date, ts, umo, kaodian, jiang, page, tixing, summary) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    now.strftime("%Y-%m-%d"), now.timestamp(), umo,
                    kaodian or "", jiang or "", page or "", "", (question or "")[:80],
                ),
            )
            conn.commit()
            conn.close()
            logger.info(f"[KaoyanMath] 学习档案+1：{kaodian or '?'} 第{jiang or '?'}讲 P.{page or '?'}")
        except Exception as e:
            logger.error(f"[KaoyanMath] 写学习档案失败：{e}")

    @staticmethod
    def _first_jiang_page(page_hint: str) -> tuple[str, str]:
        """从已解析的页码线索字符串里取讲次/页码（确定性，给学习档案用）。
        若没有明确"第X讲"，从例题号推断（例17.1 → 第17讲）作为兜底。"""
        jiang = page = ""
        mj = re.search(r"第(\d+)讲", page_hint or "")
        if mj:
            jiang = mj.group(1)
        else:
            # 兜底：从"例X.Y"推断讲次（X = 讲次）
            me = re.search(r"例(\d+)\.\d+", page_hint or "")
            if me:
                jiang = me.group(1)
        mp = re.search(r"P\.?\s*([0-9]+)", page_hint or "")
        if mp:
            page = mp.group(1)
        return jiang, page

    async def _name_kaodian(self, question: str, page_hint: str) -> str:
        """聚焦的一次 flash 调用：只给这道题起个考点名。单一职责，弱模型也能稳（比附 [[KM]] 标记可靠）。"""
        try:
            prov = self.context.get_provider_by_id(CLASSIFY_PROVIDER_ID)
            if not prov:
                return ""
            resp = await prov.text_chat(
                prompt=KAODIAN_NAME_PROMPT.format(q=(question or "")[:300], hint=page_hint or "（无）"),
                session_id=f"小金毛:FriendMessage:{OWNER_QQ}", contexts=[], func_tool=None,
            )
            name = (resp.completion_text or "").strip().splitlines()[0] if resp.completion_text else ""
            return re.sub(r'[\s"""\'\[\]【】]+', "", name)[:16]
        except Exception as e:
            logger.debug(f"[KaoyanMath] 考点命名失败（不影响主流程）：{e}")
            return ""

    async def _log_study_deferred(self, umo: str, question: str, page_hint: str,
                                   methods: list[str] | None = None):
        """答案发出后异步记档案。有方法清单时多行写入（一讲一行），D3 弱点分析自动覆盖多讲次。"""
        try:
            kaodian = await self._name_kaodian(question, page_hint)
            if methods:
                # ★新架构：每个方法写一行
                mp = re.search(r'P\.?\s*([0-9]+)', page_hint or "")
                page_fallback = mp.group(1) if mp else ""
                for method in methods:
                    mj = re.search(r'第(\d+)讲', method)
                    jiang = mj.group(1) if mj else ""
                    method_name = re.sub(r'^第\d+讲[·・·]?', '', method).split('（')[0].strip()
                    self._log_study(umo, method_name or kaodian, jiang, page_fallback, question)
            else:
                # 旧架构降级：单行写入
                jiang, page = self._first_jiang_page(page_hint)
                self._log_study(umo, kaodian, jiang, page, question)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"[KaoyanMath] 异步记档案失败：{e}")

    def _fetch_day(self, date_str: str, umo: str) -> list[dict]:
        """取某天【某用户 umo】的学习记录。严格按 umo 隔离，两位主人各算各的、绝不混。"""
        try:
            conn = sqlite3.connect(STUDY_DB_PATH)
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT kaodian, jiang, page, tixing, summary FROM study_log WHERE date=? AND umo=? ORDER BY ts",
                (date_str, umo),
            ).fetchall()
            conn.close()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"[KaoyanMath] 读学习档案失败：{e}")
            return []

    # ==================== 会话状态 ====================
    def _session_active(self, qq: str) -> bool:
        s = self._sessions.get(qq)
        if s and (time.time() - s["last_ts"]) > IDLE_TIMEOUT_SEC:
            self._sessions.pop(qq, None)
            logger.info(f"[KaoyanMath] {qq} 冷场退出学习模式")
            return False
        return s is not None

    def _enter(self, qq: str):
        if qq not in self._sessions:
            logger.info(f"[KaoyanMath] {qq} 进入学习模式")
        self._sessions[qq] = {"last_ts": time.time(), "chat_streak": 0}

    def _exit(self, qq: str):
        if qq in self._sessions:
            self._sessions.pop(qq, None)
            logger.info(f"[KaoyanMath] {qq} 退出学习模式")

    # ==================== 工具 ====================
    @staticmethod
    def _image_urls(event: AstrMessageEvent) -> list:
        urls = []
        for comp in (event.message_obj.message or []):
            if isinstance(comp, Image):
                u = getattr(comp, "url", None) or getattr(comp, "file", None) or getattr(comp, "path", None)
                if u and isinstance(u, str) and u.startswith("http"):
                    urls.append(u)
        return urls

    @staticmethod
    def _is_exit_word(text: str) -> bool:
        core = re.sub(r"[，,。.!！~?？\s]", "", text.strip())
        if not core or len(core) > 12:
            return False
        for w in EXIT_WORDS:
            cw = w.replace(" ", "")
            if core == cw or (core.startswith(cw) and len(core) <= len(cw) + 2):
                return True
        return False

    async def _gen_ack(self, caller: str, umo: str, ocr_text: str = "") -> str:
        """用 flash 生成一句收到确认，视题目数量决定是否问哪道，与 solve_task 并行跑，约 1s。"""
        try:
            clf = self.context.get_provider_by_id(CLASSIFY_PROVIDER_ID)
            if not clf:
                return "老大发题啦！来了来了！"
            snippet = (ocr_text or "")[:400]
            ocr_ctx = f"照片识别到的内容（节选）：\n{snippet}\n\n" if snippet.strip() else ""
            resp = await asyncio.wait_for(
                clf.text_chat(
                    prompt=(
                        f"你是小金毛，{caller}刚发来一张数学题照片。{ocr_ctx}"
                        "用活泼粘人的小狗语气回一句话。"
                        "【判断规则】如果照片里只有一道题，直接热情说收到就好，不要多问；"
                        "如果能看出有好几道题，才问TA是要讲哪道。"
                        "要热情可爱，可以叫老大，可以用感叹号，20字以内，不解题，只输出那一句话本身。"
                    ),
                    session_id=umo, contexts=[], func_tool=None,
                ),
                timeout=5.0,
            )
            ack = (resp.completion_text or "").strip()
            return ack if ack else "老大发题啦！来了来了！"
        except Exception:
            return "老大发题啦！来了来了！"

    # 备用兜底（flash 失败时随机挑一句，避免每次同一句死板）
    _SCRIBBLE_FALLBACKS = [
        "{c}！！狗脑子转得快但爪子写不快，你等等！",
        "（狗爪子欻欻欻地在草稿纸上写起来……）",
        "让狗想一下，这就趴草稿纸上给你写！",
        "{c}稍等！狗叼起笔在草稿纸上划拉了～",
    ]

    async def _gen_scribble_ack(self, caller: str, umo: str) -> str:
        """开始解题时发的"等狗在草稿纸上写一下"——flash 现生成，每次不同、调皮，不硬编码。"""
        import random
        try:
            clf = self.context.get_provider_by_id(CLASSIFY_PROVIDER_ID)
            if not clf:
                raise RuntimeError("no clf")
            resp = await asyncio.wait_for(
                clf.text_chat(
                    prompt=(
                        f"你是只叫小金毛的狗，{caller}刚让你解一道数学题，你要趴在草稿纸上算。"
                        f"现在回一句话，意思是『你等等，让狗在草稿纸上写一下』，但【每次都要换不同说法】，"
                        f"要有小狗的调皮劲儿。可以学这种味道（别照抄）："
                        f"『{caller}！！狗脑子转得快但爪子写不快你等等！』『让狗思考一下写在草稿纸上』"
                        f"『（狗爪子欻欻欻地写下了公式。）』——用括号写动作也很有趣。"
                        f"25字以内，只输出那一句话本身，不要解题、不要公式。"
                    ),
                    session_id=umo, contexts=[], func_tool=None,
                ),
                timeout=5.0,
            )
            line = (resp.completion_text or "").strip()
            if line:
                return line
        except Exception:
            pass
        return random.choice(self._SCRIBBLE_FALLBACKS).format(c=caller)

    async def _vision_ocr(self, event: AstrMessageEvent, urls: list):
        try:
            vision = self.context.get_provider_by_id(VISION_PROVIDER_ID)
            if not vision:
                return None
            resp = await vision.text_chat(
                prompt=VISION_PROMPT, session_id=event.unified_msg_origin,
                contexts=[], func_tool=None, image_urls=urls[:1],
            )
            ocr = (resp.completion_text or "").strip()
        except Exception as e:
            logger.error(f"[KaoyanMath] 看图失败：{e}")
            return None
        if (not ocr) or ("NOT_MATH" in ocr.upper()):
            return None
        return ocr

    async def _classify_study(self, event: AstrMessageEvent, text: str) -> bool:
        try:
            clf = self.context.get_provider_by_id(CLASSIFY_PROVIDER_ID)
            if not clf:
                return False
            resp = await clf.text_chat(
                prompt=CLASSIFY_PROMPT.format(msg=text[:200]),
                session_id=event.unified_msg_origin, contexts=[], func_tool=None,
            )
            out = (resp.completion_text or "").strip()
            return ("学习" in out) and ("闲聊" not in out)
        except Exception as e:
            logger.debug(f"[KaoyanMath] 意图判别失败兜底闲聊：{e}")
            return False

    async def _judge_full(self, event: AstrMessageEvent, text: str) -> bool:
        """自然语言判定老大这句是不是想直接要【完整解答】。关键词已先命中的不会走到这。"""
        if not (text or "").strip():
            return False  # 没文字（纯图）→ 默认引导，靠后续追问升级
        try:
            clf = self.context.get_provider_by_id(CLASSIFY_PROVIDER_ID)
            if not clf:
                return False
            resp = await clf.text_chat(
                prompt=FULL_JUDGE_PROMPT.format(msg=text[:200]),
                session_id=event.unified_msg_origin, contexts=[], func_tool=None,
            )
            out = (resp.completion_text or "").strip()
            return ("完整" in out) and ("引导" not in out)
        except Exception as e:
            logger.debug(f"[KaoyanMath] 完整解答判定失败兜底引导：{e}")
            return False

    async def _retrieve(self, event: AstrMessageEvent, question: str) -> tuple[str, str]:
        """返回 (检索原文, 页码线索)。页码线索由插件从检索结果解析，喂给 LLM 防说错页。"""
        if retrieve_knowledge_base is None:
            return "", ""
        try:
            kb = await retrieve_knowledge_base(question, event.unified_msg_origin, self.context)
            kb = str(kb) if kb else ""
            return kb, self._parse_page_hint(kb, question)
        except Exception as e:
            logger.debug(f"[KaoyanMath] 检索跳过：{e}")
            return "", ""

    async def _solve_internal(self, question: str, session_id: str) -> tuple[str, list[str]]:
        """★v0.8.0 内部解题：PRO 完整解题 + 提取方法清单。结果不发给用户，只供精准检索和引导用。"""
        try:
            prov = self.context.get_provider_by_id(SOLVE_PROVIDER_ID)
            if not prov:
                logger.warning("[KaoyanMath] SOLVE_PROVIDER_ID 未找到，跳过内部解题")
                return "", []
            resp = await asyncio.wait_for(
                prov.text_chat(
                    prompt=_build_solve_prompt(question),
                    session_id=session_id, contexts=[], func_tool=None,
                ),
                timeout=60.0,
            )
            text = (resp.completion_text or "").strip()
            methods = self._parse_methods(text)
            logger.info(f"[KaoyanMath] 内部解题完成，方法清单：{methods}")
            return text, methods
        except asyncio.TimeoutError:
            logger.warning("[KaoyanMath] 内部解题超时（35s），降级到旧架构")
            return "", []
        except Exception as e:
            logger.error(f"[KaoyanMath] 内部解题失败：{e}")
            return "", []

    @staticmethod
    def _parse_methods(solve_text: str) -> list[str]:
        """从 _solve_internal 输出的【方法清单】块里提取方法列表。"""
        m = re.search(r'【方法清单】\s*(.*?)(?:\Z|====)', solve_text, re.DOTALL)
        if not m:
            return []
        lines = m.group(1).strip().splitlines()
        methods = []
        for line in lines:
            line = line.strip().lstrip('-·•* ').strip()
            if re.search(r'第\d+讲', line) and len(line) >= 4:
                methods.append(line[:80])
        return methods[:5]

    async def _retrieve_multi(self, methods: list[str], event: AstrMessageEvent, question: str) -> tuple[dict, str]:
        """为每个方法并行检索 KB，返回 {方法标签: KB原文} 和合并 page_hint。"""
        if not methods:
            kb, hint = await self._retrieve(event, question)
            return ({"综合": kb} if kb else {}), hint

        # 并行检索（方法名 + 题目前100字作为查询）
        queries = [(m.split('（')[0].strip(), f"{m[:30]} {question[:100]}") for m in methods[:4]]
        tasks = [self._retrieve(event, q) for _, q in queries]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        kb_by_method: dict[str, str] = {}
        all_hints: list[str] = []
        for (label, _), result in zip(queries, results):
            if isinstance(result, Exception):
                continue
            kb, hint = result
            if kb:
                kb_by_method[label] = kb[:600]  # 每个方法最多600字防 prompt 超长
            if hint:
                all_hints.append(hint)

        combined_hint = "；".join(dict.fromkeys(all_hints))
        if not kb_by_method:  # 全部检索失败 → fallback 到整题检索
            kb, hint = await self._retrieve(event, question)
            return ({"综合": kb} if kb else {}), hint
        return kb_by_method, combined_hint

    @staticmethod
    def _parse_page_hint(kb_text: str, question: str = "") -> str:
        """从检索文本里抽出讲次/页码/例题线索（chunk 文本带 ### P.xx 标题），明确列给 LLM。
        若用户问题里含明确例题号（如"例17.1"），优先找该例题的讲次和所在页，避免无关例题的噪音污染。"""
        if not kb_text:
            return ""
        jiangs = re.findall(r"第\s*(\d+)\s*讲", kb_text)
        pages = re.findall(r"###\s*P\.?\s*([0-9前后\-]+)", kb_text)
        examples = re.findall(r"例\s*([0-9]+\.[0-9]+)", kb_text)

        # 看用户问题里有没有明确指定的例题（如"例17.1"或"例题17.1"，题? 兼容两种写法）
        asked_ex = re.findall(r"例题?\s*([0-9]+\.[0-9]+)", question or "")
        if asked_ex:
            primary = asked_ex[0]   # e.g. "17.1"

            # 讲次：从例题号直接推断（17.1 → 17），比扫全文可靠
            mj = re.match(r"(\d+)\.", primary)
            primary_jiang = mj.group(1) if mj else (jiangs[0] if jiangs else "")

            # 页码：在 KB 文本里找"例17.1"最近的 ### P.xx（即该例题所在页）
            primary_page = ""
            ex_m = re.search(r"例\s*" + re.escape(primary), kb_text)
            if ex_m:
                before = kb_text[:ex_m.start()]
                pm = re.findall(r"###\s*P\.?\s*([0-9]+)", before)
                if pm:
                    primary_page = pm[-1]
            if not primary_page and pages:
                primary_page = pages[0]

            parts = []
            if primary_jiang:
                parts.append(f"讲次:第{primary_jiang}讲")
            if primary_page:
                parts.append(f"页码:P.{primary_page}")
            parts.append(f"例题:例{primary}")
            # 其他例题降为次要参考
            other = [e for e in list(dict.fromkeys(examples))[:4] if e != primary][:2]
            if other:
                parts.append("次要相关例题:" + "、".join(f"例{e}" for e in other))
            return "；".join(parts)

        # 没有明确例题 → 原逻辑
        parts = []
        if jiangs:
            parts.append("讲次:" + "、".join(f"第{j}讲" for j in list(dict.fromkeys(jiangs))[:3]))
        if pages:
            parts.append("页码:" + "、".join(f"P.{p}" for p in list(dict.fromkeys(pages))[:5]))
        if examples:
            parts.append("例题:" + "、".join(f"例{e}" for e in list(dict.fromkeys(examples))[:3]))
        return "；".join(parts)

    @staticmethod
    def _wants_full(text: str) -> bool:
        """老大这句话是不是在明确要『完整解答』。"""
        t = text or ""
        return any(trig in t for trig in FULL_SOLUTION_TRIGGERS)

    @staticmethod
    def _cn_num_to_int(s: str) -> int | None:
        """中文数字转阿拉伯，覆盖题号常见范围 1-99（如'十五'→15、'二十一'→21、'十'→10）。"""
        s = (s or "").strip()
        if not s:
            return None
        d = {'零': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4,
             '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
        if '十' not in s:
            return d.get(s)
        left, _, right = s.partition('十')
        tens = d.get(left, 1) if left else 1          # '十五'→left=''→十位记1
        ones = d.get(right, 0) if right else 0        # '二十'→right=''→个位记0
        if tens is None or ones is None:
            return None
        return tens * 10 + ones

    @classmethod
    def _extract_problem_num(cls, text: str) -> int | None:
        """从'第15题/第十五题/15题/第15问'里提取题号，阿拉伯和中文数字都认。取不到返回None。"""
        t = text or ""
        m = re.search(r'第\s*(\d{1,2})\s*[题问道]', t)
        if m:
            return int(m.group(1))
        m = re.search(r'第\s*([一二三四五六七八九十两]{1,4})\s*[题问道]', t)
        if m:
            return cls._cn_num_to_int(m.group(1))
        return None

    # 概念/区别/定义类问题：要的是听懂概念，不是解题。这类绝不能给"思路台阶+你接手"
    _CONCEPT_RE = re.compile(
        r'(有什么|有何|的)?(区别|不同|差别|差异|关系|联系)|'
        r'(是什么|什么是|啥是|啥意思|什么意思|的定义|定义是|怎么理解|如何理解|怎么定义)|'
        r'为什么|为啥|凭什么|怎么来的|怎么推(出|导)|什么叫|指的是|代表(什么|啥)'
    )

    @classmethod
    def _is_concept_question(cls, text: str) -> bool:
        """判断是不是'区别/定义/是什么/为什么'这类概念解释题（而非要TA算的解题题）。"""
        t = (text or "").strip()
        if not t:
            return False
        return bool(cls._CONCEPT_RE.search(t))

    @staticmethod
    def _slice_problem(ocr: str, num: int | None) -> str:
        """从整页OCR里切出指定题号那一道（题号锚点→下一题号锚点/结尾）。切不出返回''。"""
        if not ocr or not num:
            return ""
        # 优先：行首题号锚点（最可靠，避免命中公式里的数字，如 2^{10} 的 10）
        markers = list(re.finditer(r'(?:(?<=\n)|^)[ \t]*(\d{1,2})\s*[.．、)）]', ocr))
        if num not in {int(m.group(1)) for m in markers}:
            # 兜底：行首锚点没逮到目标题号 → 放宽到"非数字边界 + 题号 + 分隔符"
            markers = list(re.finditer(r'(?<![\d.])(\d{1,2})\s*[.．、)）]', ocr))
        for i, m in enumerate(markers):
            if int(m.group(1)) == num:
                start = m.start()
                end = markers[i + 1].start() if i + 1 < len(markers) else len(ocr)
                seg = ocr[start:end].strip()
                return seg if len(seg) >= 4 else ""
        return ""

    def _stash(self, umo: str, question: str, caller: str, user_text: str = "",
               is_problem: bool = False, solve_task=None):
        # 图文/连发的多条消息合并成一个问题（15秒内），避免后一条把前一条覆盖
        now = time.time()
        prev = self._pending.get(umo)
        if prev and (now - prev["ts"]) < 15:
            question = (prev["question"] + "\n\n" + question).strip()
            user_text = (prev.get("user_text", "") + " " + user_text).strip()
            is_problem = is_problem or prev.get("is_problem", False)
            solve_task = solve_task or prev.get("solve_task")  # 保留已启动的task
        self._pending[umo] = {"question": question, "caller": caller, "ts": now,
                              "user_text": user_text, "is_problem": is_problem,
                              "solve_task": solve_task}

    # ==================== 主路由：判断+准备(不发答案, 放行给陪聊管道) ====================
    @filter.event_message_type(filter.EventMessageType.PRIVATE_MESSAGE, priority=ROUTE_PRIORITY)
    async def on_private(self, event: AstrMessageEvent):
        qq = str(event.get_sender_id())
        caller = ALLOWED_USERS.get(qq)
        if caller is None:
            return  # 非白名单 → 放行

        self._ensure_bg()  # 懒启动每日总结后台循环（首条消息时）

        urls = self._image_urls(event)
        text = (event.message_str or "").strip()
        active = self._session_active(qq)

        # ===== 有图片：判是不是数学题 =====
        if urls:
            ocr = await self._vision_ocr(event, urls)
            if ocr is None:
                return  # 自拍/表情/生活照 → 放行陪聊，不动学习状态
            self._enter(qq)
            # ★C 告知 LivingMemory 跳过记忆检索（学习模式已有足够上下文，向量检索是浪费）
            event.set_extra("_kaoyan_learning", True)

            # ★根治"先发图再发字走两条路 / 抢答随机一道"：照片里 ≥2 道题且本条没指明哪道时，
            #   图片这一轮【只问"讲哪道"、不抢答】(stop_event 挂起)，等下一条"第X题"来了再真正解。
            #   否则图片轮会先答一道随机题(渲染成图)，等用户说第X题时 stash 已被弹走→陪聊狗裸答另一道
            #   (原始文字带公式看不懂)，于是"图+文各答一遍、还答错题"。
            anchors = re.findall(r'(?m)^[ \t]*(\d{1,2})\s*[.．、)）]', ocr)
            cap_focus = self._extract_problem_num(text) if text else None
            ambiguous = (len({int(a) for a in anchors}) >= 2) and not cap_focus

            if ambiguous:
                try:
                    ack = await self._gen_ack(caller, event.unified_msg_origin, ocr_text=ocr)
                    await self.context.send_message(
                        event.unified_msg_origin, MessageChain([Plain(ack)])
                    )
                except Exception:
                    pass
                # 挂起整页OCR，标记"等选题"，先不解题；下一条文字说"第X题"再接力
                self._stash(event.unified_msg_origin, ocr, caller, user_text="",
                            is_problem=True, solve_task=None)
                p = self._pending.get(event.unified_msg_origin)
                if p:
                    p["awaiting_focus"] = True
                event.stop_event()  # 图片轮不答题，避免抢答随机题
                return

            # 单题 / 配文已指明哪道 → 直接解（配文指明就先切出单题，省得整页超时）
            base = self._slice_problem(ocr, cap_focus) if cap_focus else ""
            question = base or ocr
            if text:
                question = f"{question}\n\n【{caller}的要求】：{text}"
            # ★v0.8.1：OCR完成后立即后台启动内部解题，和框架LLM pipeline并行（节省约10-15s）
            solve_task = asyncio.create_task(self._solve_internal(question, event.unified_msg_origin))
            # ★A 单题直接开解 → 发一句调皮的"等狗在草稿纸上写"，与 solve_task 并行，缓解等待
            try:
                ack = await self._gen_scribble_ack(caller, event.unified_msg_origin)
                await self.context.send_message(
                    event.unified_msg_origin, MessageChain([Plain(ack)])
                )
            except Exception:
                pass
            self._stash(event.unified_msg_origin, question, caller, user_text=text,
                        is_problem=True, solve_task=solve_task)
            return  # 不 stop_event！放行给陪聊管道，on_llm_request 再插手

        # ===== 纯文字 =====
        if not text:
            return

        # ★接力：有挂起的"等选题"图片，这条文字若指明第几题 → 接力成单题学习轮
        pend = self._pending.get(event.unified_msg_origin)
        if pend and pend.get("awaiting_focus") and pend.get("is_problem"):
            fn = self._extract_problem_num(text)
            if fn:
                self._enter(qq)
                event.set_extra("_kaoyan_learning", True)
                sliced = self._slice_problem(pend["question"], fn)
                solve_q = sliced or pend["question"]
                pend["user_text"] = text           # augment 据此提取题号+裁单题(展示用)
                pend["awaiting_focus"] = False
                pend["ts"] = time.time()
                # 立即按单题预解，和后续 LLM pipeline 并行(省 10-15s)；标记防 augment 丢弃
                pend["solve_task"] = asyncio.create_task(self._solve_internal(solve_q, event.unified_msg_origin))
                pend["solve_task_single"] = True
                # 确认题号、开始解题 → 发一句调皮的"等狗在草稿纸上写一下"
                try:
                    ack = await self._gen_scribble_ack(caller, event.unified_msg_origin)
                    await self.context.send_message(
                        event.unified_msg_origin, MessageChain([Plain(ack)])
                    )
                except Exception:
                    pass
                logger.info(f"[KaoyanMath] {event.unified_msg_origin} ★接力选题：第{fn}题，单题预解+放行 augment")
                return  # 放行，augment 处理这一轮(user_text 有题号→聚焦生效)
            # 没指明题号(如"随便讲一道") → 落到下面正常分类

        # 学习模式中：明说结束词 → 退出
        if active and self._is_exit_word(text):
            self._exit(qq)
            return  # 放行，陪聊狗自然回应"谢谢小狗"

        is_study = await self._classify_study(event, text)
        if is_study:
            self._enter(qq)
            event.set_extra("_kaoyan_learning", True)  # ★C
            self._stash(event.unified_msg_origin, text, caller, user_text=text)
            return  # 放行给陪聊管道

        # 闲聊
        if active:
            s = self._sessions.get(qq)
            if s:
                s["chat_streak"] += 1
                s["last_ts"] = time.time()
                if s["chat_streak"] >= MAX_CHAT_STREAK:
                    self._exit(qq)
        return  # 放行给陪聊

    # ==================== 在陪聊狗思考的最后一刻插手：塞书+换pro脑子 ====================
    @filter.on_llm_request(priority=LLM_HOOK_PRIORITY)
    async def augment_for_study(self, event: AstrMessageEvent, req=None, *args, **kwargs):
        if req is None:
            return
        umo = event.unified_msg_origin
        pend = self._pending.pop(umo, None)
        if not pend:
            return  # 不是学习轮 → 不动，陪聊狗照常
        if (time.time() - pend["ts"]) > PENDING_TTL_SEC:
            return  # 太旧，丢弃

        question = pend["question"]
        caller = pend["caller"]
        user_text = pend.get("user_text", "")
        is_problem = pend.get("is_problem", False)  # True=图片题，False=文字追问

        # ★v0.9.0 架构简化：废除引导/完整判断，统一完整解题模式
        # （旧的 _wants_full / _judge_full 判断逻辑删除，不再需要）

        # ★根治"问一道却讲整页 / 不回归课本"：用户点名某题（"第15题"和"第十五题"都认）时，
        # 从整页OCR物理切出这一道题，让 PRO解题 / KB检索 / 讲解全程只针对单题。
        # 关键：单题不会把 PRO 拖到超时→不降级→走新架构(含🧠回归课本)，也不会逐题批改。
        # ★兜底：照片那条 stash 的 user_text 恒为空（图片没配文字），后发的"第十二题"这类
        #   纯指代追问又常被 _classify_study 判成"非学习"而没并进 stash → user_text='' → 聚焦失效。
        #   但当前这轮的真实消息就挂在 event 上，直接拿它补出题号。
        cur_msg = (event.message_str or "").strip()
        if not cur_msg and req.prompt:
            cur_msg = re.sub(r"<RAG-Faiss-Memory>.*?</RAG-Faiss-Memory>", "",
                             req.prompt, flags=re.DOTALL).strip()
        focus_text = user_text.strip() or cur_msg
        focus_num = self._extract_problem_num(focus_text)
        # ★图片单发（无文字）时，若 OCR 只含一道题的题号，自动聚焦该题（治"sliced=空+模型混题"）
        if not focus_num and is_problem:
            _ocr_anchors = re.findall(r'(?m)^[ \t]*(\d{1,2})\s*[.．、)）]', question)
            _uniq_anchors = list(dict.fromkeys(_ocr_anchors))
            if len(_uniq_anchors) == 1:
                try:
                    focus_num = int(_uniq_anchors[0])
                except (ValueError, IndexError):
                    pass
        sliced = self._slice_problem(question, focus_num) if (focus_num and is_problem) else ""
        # 概念/区别/定义类（纯文字问的）：要听懂概念，不解题 → 走解释模板，不给"思路台阶+你接手"
        is_concept = (not is_problem) and self._is_concept_question(focus_text)
        # ★诊断（定位"聚焦/单题裁剪到底生效没"，看准病因后再删）：无条件打印关键中间量
        _anchors = re.findall(r'(?m)^[ \t]*(\d{1,2})\s*[.．、)）]', question)
        logger.info(
            f"[KaoyanMath] {umo} 聚焦诊断｜user_text={user_text!r}｜cur_msg={cur_msg[:30]!r}"
            f"｜focus_text={focus_text[:30]!r}｜focus_num={focus_num}｜is_concept={is_concept}"
            f"｜is_problem={is_problem}｜sliced={('成功'+str(len(sliced))+'字') if sliced else '空'}"
            f"｜OCR行首题号锚点={_anchors[:12]}"
        )
        if sliced:
            question = sliced
            # 接力选题时已按单题预解(solve_task_single)，别丢；否则预启动的是整页solve(必超时)，废弃改单题重解
            if not pend.get("solve_task_single"):
                pend["solve_task"] = None
            logger.info(
                f"[KaoyanMath] {umo} ★聚焦第{focus_num}题：已从整页OCR裁出单题"
                f"({len(sliced)}字)，solve_task={'沿用单题预解' if pend.get('solve_task_single') else '改单题重解'}"
            )

        # ★v0.8.1：图片题优先取 on_private 里提前启动的 solve_task（和框架pipeline并行）
        if is_problem:
            solve_task = pend.get("solve_task")
            if solve_task:
                solution_sketch, methods = await solve_task  # _solve_internal内部已处理超时和异常
            else:
                solution_sketch, methods = await self._solve_internal(question, umo)
        else:
            solution_sketch, methods = "", []

        # 传给模板的题面：裁出单题就直接用单题；裁不出但点了题号，至少文案上死死聚焦
        if focus_num and not sliced and focus_text.strip():
            display_question = f"【只讲第{focus_num}题，其余题一个字都不要碰】完整题面如下：\n{question}"
        else:
            display_question = question

        if methods:
            # ===== 新架构：方法精准检索 =====
            kb_by_method, page_hint = await self._retrieve_multi(methods, event, question)
            page_hint = page_hint or NO_PAGE_HINT

            if kb_by_method:
                parts = [f"【{label}】\n{kb}" for label, kb in kb_by_method.items()]
                kb_ctx_grouped = "\n\n".join(parts)
            else:
                kb_ctx_grouped = NO_KB_HINT

            # v0.9.0：统一用完整解题模板（废除引导/完整分支）
            if is_concept:
                # 概念题仍用旧的解释模板（不涉及解题，保持原样）
                tmpl = EXPLAIN_DIRECTIVE_TMPL
                kb_ctx = kb_ctx_grouped  # EXPLAIN 模板用 kb_ctx 参数
                directive = tmpl.format(
                    caller=caller, kb_ctx=kb_ctx, question=display_question,
                    page_hint=page_hint, formula_rules=_FORMULA_RULES,
                )
            else:
                tmpl = UNIFIED_SOLVE_TMPL
                directive = tmpl.format(
                    caller=caller,
                    solution_sketch=solution_sketch or "(内部解题返回为空)",
                    kb_ctx_grouped=kb_ctx_grouped,
                    question=display_question,
                    formula_rules=_FORMULA_RULES,
                )
            logger.info(
                f"[KaoyanMath] {umo} ★新架构：{'概念解释' if is_concept else '完整解题'}模式，"
                f"methods={methods}，检索覆盖={list(kb_by_method.keys()) if not is_concept else '概念无methods'}"
            )
        else:
            # ===== 旧架构降级：追问/内部解题失败时，退回原 KB 检索 =====
            kb, page_hint = await self._retrieve(event, question)
            kb_ctx = kb if kb else NO_KB_HINT
            page_hint = page_hint if page_hint else NO_PAGE_HINT
            if is_concept:
                tmpl = EXPLAIN_DIRECTIVE_TMPL
            else:
                # v0.9.0：旧架构也统一用完整解题（废除 GUIDE_DIRECTIVE_TMPL）
                # 但旧架构没 solution_sketch，用占位
                tmpl = UNIFIED_SOLVE_TMPL.replace(
                    "※ 内部解题路径（PRO 已解好，你据此了解解法就行，别直接复述给用户）：\n{solution_sketch}\n\n",
                    ""
                ).replace("{kb_ctx_grouped}", "{kb_ctx}")
            directive = tmpl.format(
                caller=caller, kb_ctx=kb_ctx, question=display_question,
                page_hint=page_hint, formula_rules=_FORMULA_RULES,
            )
            _mode = '概念解释' if is_concept else '完整解题（旧架构降级）'
            logger.info(
                f"[KaoyanMath] {umo} 旧架构降级：模式={_mode}，"
                f"is_problem={is_problem}，检索{'命中' if kb else '未命中'}"
            )

        # ★ 学习模式噪音清理：只保留基础人格 + shared_pet 近况，剔除其他插件注入
        # 1) extra_user_content_parts：清除 owner_profile(<主人档案·>) 和 self_learning(<context>)
        #    保留 shared_pet(<伙伴近况>)，让小狗知道对方状态（有助于学习中自然关心对方）
        if hasattr(req, "extra_user_content_parts"):
            req.extra_user_content_parts = [
                p for p in req.extra_user_content_parts
                if not (
                    getattr(p, "text", "").startswith("<主人档案·")
                    or getattr(p, "text", "").startswith("<档案>")
                    or getattr(p, "text", "").startswith("<context>")
                )
            ]
        # 2) req.prompt：清除 LivingMemory 注入的长期记忆块（deepseek_v4 模式前置到 prompt）
        if req.prompt and "<RAG-Faiss-Memory>" in req.prompt:
            req.prompt = re.sub(
                r"<RAG-Faiss-Memory>.*?</RAG-Faiss-Memory>\n*", "",
                req.prompt, flags=re.DOTALL
            ).strip()
        # 3) req.contexts：清除 LivingMemory 的假工具调用消息（fake_recall_ 前缀）
        if req.contexts:
            def _is_fake_recall(msg: dict) -> bool:
                for tc in msg.get("tool_calls", []):
                    if isinstance(tc, dict) and tc.get("id", "").startswith("fake_recall_"):
                        return True
                if msg.get("role") == "tool" and msg.get("tool_call_id", "").startswith("fake_recall_"):
                    return True
                return False
            req.contexts = [m for m in req.contexts if not (isinstance(m, dict) and _is_fake_recall(m))]

        # 若用户明确指定了某道题，在指令最前面强调只讲那道，忽略照片里的其他题
        if focus_num:
            directive = (
                f"【聚焦约束·最高优先级】{caller} 明确说只要第 {focus_num} 题，"
                f"其他题的点评、是否做对、方法分析一字都不要写，只讲这一道。\n"
            ) + directive

        req.system_prompt = (req.system_prompt or "") + directive
        # Keep the selected provider's model; a foreign model ID is not portable.
        event.set_extra(STUDY_FLAG, caller)
        event.set_extra("_km_question", question)
        event.set_extra("_km_pagehint", page_hint)
        event.set_extra("_km_methods", methods)  # 新增：供多行写 study_log 用

    # ==================== 发送前：把学习轮回答的【解题正文】渲染成图 ====================

    @staticmethod
    def _split_for_render(text: str) -> tuple:
        """★v0.9.0 重写：识别新三部分结构 📖🧠💡，按块分配渲染方式。
        - 📖 书上相关知识点 → 文字气泡（纯口语·零公式）
        - 🧠 完整解题过程 → 草稿纸图（所有公式在这）
        - 💡 解题思路复盘 → 文字气泡（纯口语·零公式）
        返回：(opening, middle_for_render, closing)
        - opening: 📖 块 + 🧠 前的任何开场白
        - middle_for_render: 🧠 块内容
        - closing: 💡 块内容
        """
        # 识别三块标记（emoji 可能带空格/冒号）
        book_marker = re.compile(r'^\s*[\U0001F4D6📖]\s*[书上相关知识点：]*', re.MULTILINE)
        solve_marker = re.compile(r'^\s*[\U0001F9E0🧠]\s*[完整解题过程：]*', re.MULTILINE)
        think_marker = re.compile(r'^\s*[\U0001F4A1💡]\s*[解题思路复盘：]*', re.MULTILINE)

        book_match = book_marker.search(text)
        solve_match = solve_marker.search(text)
        think_match = think_marker.search(text)

        # 若模型没按新格式输出标记，降级旧逻辑（按步骤号/公式分）
        if not solve_match:
            paras = [p.strip() for p in text.split('\n\n') if p.strip()]
            if not paras:
                return '', text.strip(), ''
            solve_start = re.compile(
                r'^(\$\$|\d{1,2}\s*[.、)）]|第[一二三四五六七八九十\d]+步|[①②③④⑤⑥⑦⑧⑨⑩])'
            )
            def _img_worthy(p):
                return bool(solve_start.match(p)) or ('$' in p)
            idxs = [i for i, p in enumerate(paras) if _img_worthy(p)]
            if not idxs:
                return '', text.strip(), ''
            first, last = idxs[0], idxs[-1]
            opening = '\n'.join(paras[:first]).strip()
            closing = '\n'.join(paras[last + 1:]).strip()
            middle = '\n\n'.join(paras[first:last + 1])
            return opening, middle, closing

        # 新格式：提取各块
        opening_parts = []
        middle_text = ''
        closing_text = ''

        # 📖 块（若有）
        if book_match:
            book_start = book_match.end()
            book_end = solve_match.start() if solve_match else len(text)
            book_content = text[book_start:book_end].strip()
            if book_content:
                opening_parts.append(book_content)

        # 🧠 块
        solve_start = solve_match.start()
        solve_content_start = solve_match.end()
        solve_end = think_match.start() if think_match else len(text)
        middle_text = text[solve_content_start:solve_end].strip()

        # 💡 块（若有）
        if think_match:
            think_content_start = think_match.end()
            closing_text = text[think_content_start:].strip()

        # 🧠 之前的任何开场白（模型可能在 📖 前写了一句话）
        if book_match and book_match.start() > 0:
            preamble = text[:book_match.start()].strip()
            if preamble:
                opening_parts.insert(0, preamble)
        elif not book_match and solve_match.start() > 0:
            preamble = text[:solve_match.start()].strip()
            if preamble:
                opening_parts.insert(0, preamble)

        opening = '\n\n'.join(opening_parts)
        return opening, middle_text, closing_text

    @staticmethod
    def _count_math_envs(text: str) -> int:
        """统计文本中 $...$ / $$...$$ 数学环境数量，用于决定是否图片渲染"""
        n = len(re.findall(r'\$\$[\s\S]+?\$\$', text))
        n += len(re.findall(r'\$(?!\$)[^\n$]{1,400}?\$', text))
        return n

    @staticmethod
    def _render_math_image(raw_text: str) -> list:
        """
        把含 $...$ / $$...$$ LaTeX 公式的解题文本用 matplotlib mathtext 渲染成 PNG。
        中文部分使用 Microsoft YaHei，数学部分使用 STIX 字体（matplotlib 内置）。
        ★大字号 + 窄图 + 公式独占行且比正文大；内容长则分页，返回多张图的 bytes 列表。
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.font_manager as fm
        from io import BytesIO

        # --- 预处理 ---
        t = raw_text
        # 去掉机器标记残骸
        t = re.sub(r'\[\[.*?\]\]', '', t, flags=re.DOTALL)
        # 去掉 Markdown（**加粗** 等）
        t = t.replace('**', '').replace('__', '')
        t = re.sub(r'(?m)^\s*#{1,6}\s*', '', t)

        # 先替换有意义的 emoji 为可读文字，再去掉其余（Microsoft YaHei 无彩色 emoji）
        t = (t.replace('\U0001F4D6', '[书]')    # 📖
              .replace('\U0001F4A1', '[提示]')   # 💡
              .replace('\U0001F4CD', '')          # 📍（装饰性，去掉）
              .replace('\U0001F43E', ''))         # 🐾（装饰性，去掉）

        def _strip_emoji(s: str) -> str:
            out = []
            for c in s:
                cp = ord(c)
                if cp < 0x2600:                    # ASCII / Latin / 希腊等
                    out.append(c)
                elif 0x4E00 <= cp <= 0x9FFF:       # CJK 统一汉字
                    out.append(c)
                elif 0x3000 <= cp <= 0x303F:       # CJK 标点
                    out.append(c)
                elif 0xFF00 <= cp <= 0xFFEF:       # 全角字符
                    out.append(c)
                # 其余高码位（emoji 等）全丢掉
            return ''.join(out)
        t = _strip_emoji(t)

        # 定界符规范化：旧格式 \[...\] / \(...\) → $ 格式
        t = re.sub(r'\\\[\s*([\s\S]+?)\s*\\\]', lambda m: '\n$$' + m.group(1).strip() + '$$\n', t)
        t = re.sub(r'\\\(\s*(.+?)\s*\\\)', r'$\1$', t)

        # ★★ 强化预处理：把 mathtext 不支持的命令提前转成它认识的格式，治根本 ★★
        # 1) 文本模式命令 → mathtext 不支持，转成纯内容或 \mathrm
        t = re.sub(r'\\rm\s+', r'\\mathrm ', t)           # \rm d → \mathrm d
        t = re.sub(r'\{\\rm\s+([^}]+)\}', r'\\mathrm{\1}', t)  # {\rm d} → \mathrm{d}
        t = re.sub(r'\\text\{([^}]+)\}', r'\1', t)        # \text{微分} → 微分（纯文字）
        t = re.sub(r'\\textrm\{([^}]+)\}', r'\1', t)
        t = re.sub(r'\\textit\{([^}]+)\}', r'\1', t)
        t = re.sub(r'\\textbf\{([^}]+)\}', r'\1', t)
        # 2) 间距命令 → 转空格或删除（mathtext 不支持 \quad \qquad 等）
        for cmd in [r'\\quad', r'\\qquad', r'\\,', r'\\;', r'\\:', r'\\!']:
            t = t.replace(cmd, ' ')
        # 3) 其他 mathtext 易错命令
        t = t.replace(r'\,', ' ')   # 小间距
        t = re.sub(r'\\displaystyle\s*', '', t)  # mathtext 忽略 displaystyle
        t = re.sub(r'\\limits\s*', '', t)        # mathtext 忽略 limits
        # 4) \big \Big \bigg \Bigg 系列（mathtext 完全不支持）→ 直接剥掉修饰词，保留后面定界符
        t = re.sub(r'\\[bB]igg?[lr]?\s*', '', t)

        # ★健壮性：模型偶发的坏公式会让 mathtext 抛 ParseException 拖垮整张图，先清掉
        # 1) \begin{array/matrix/cases…}…\end{…}（mathtext 不支持）→ 连同外层 $ 拆成纯文本
        def _flatten_env(m):
            body = re.sub(r'\\\\', '\n', m.group(2))          # 换行符
            body = body.replace('&', '   ')                    # 列分隔 → 空格
            body = re.sub(r'\\[a-zA-Z]+', ' ', body)           # \hline \downarrow 等命令删掉
            body = re.sub(r'[{}$]', ' ', body)
            return '\n' + '\n'.join(s.strip() for s in body.split('\n') if s.strip()) + '\n'
        t = re.sub(r'\${0,2}\s*\\begin\{([a-zA-Z*]+)\}(?:\{[^}]*\})?(.*?)\\end\{\1\}\s*\${0,2}',
                   _flatten_env, t, flags=re.DOTALL)
        # 2) 空 \frac{}{…} / \frac{…}{} → 填占位，避免空壳
        t = re.sub(r'\\frac\s*\{\s*\}', r'\\frac{\\,}', t)
        t = re.sub(r'(\\frac\{[^{}]*\})\s*\{\s*\}', r'\1{\\,}', t)

        # ★★★ 新增：修复模型输出的空壳公式（根因分析：PRO偶尔吞掉公式内容） ★★★
        # 3) 裸上下标（无基数）→ 删除整个公式定界符，避免 mathtext 崩溃
        #    如 $^2$ → 删除、$_{(0,0)}$ → 删除、$$^2=$$ → 删除
        t = re.sub(r'\$\$?\s*[\^_]\{[^}]*\}\s*\$\$?', ' ', t)  # 纯上标或纯下标
        t = re.sub(r'\$\$?\s*[\^_]\{[^}]*\}\s*=\s*\$\$?', ' ', t)  # 空壳等式（如 $$^2=$$）
        # 4) \left 后面没有紧跟定界符（语法错误）→ 删除 \left
        #    如 \left^2 → ^2、\left= → =
        t = re.sub(r'\\left(?![(\[\\{|])', '', t)
        t = re.sub(r'\\right(?![)\]\\}|])', '', t)
        # 5) \left...\right 之间完全为空或只有空格 → 删除整个结构
        #    如 $$\left \right=$$ → $$=$$
        t = re.sub(r'\\left\s*\\right', '', t)
        # 6) 等式右边为空的 display 公式 → 补占位符
        #    如 $$...=$$ → $$...=\square$$
        t = re.sub(r'(\$\$[^$]+)=\s*\$\$', r'\1= \\square $$', t)
        # 7) 行内公式只有符号无内容 → 删除
        #    如 两边同乘 $^2$： → 两边同乘：
        t = re.sub(r'\$\s*[\^_\+\-\*/=]\s*\$', ' ', t)

        # 折叠多行 $$...$$ 为单行
        t = re.sub(r'\$\$\s*([\s\S]+?)\s*\$\$', lambda m: '\n$$' + m.group(1).strip() + '$$\n', t)
        # 修复 \left/\right 后跟空格的非法写法（如 \left \sim → \sim）
        # matplotlib mathtext 要求 \left 必须紧跟定界符，否则 ParseSyntaxException
        t = re.sub(r'\\(left|right)\s+', '', t)
        # 修复 \frac 不带花括号简写（matplotlib mathtext 要求 \frac{num}{den}）
        # 例：\frac12 → \frac{1}{2}，\frac{1}2 → \frac{1}{2}
        t = re.sub(r'\\frac(?!\{)(\S)(\S)', r'\\frac{\1}{\2}', t)
        t = re.sub(r'\\frac(\{[^}]*\})(?!\{)([^\s{])', r'\\frac\1{\2}', t)
        # 上下标里的 \frac{a}{b} 改为 a/b，避免分子飘到画面顶部破坏布局
        t = re.sub(r'(\^|_)\{\\frac\{([^}]+)\}\{([^}]+)\}\}', r'\1{\2/\3}', t)

        # 3) 清行内残留的落单 $$，并修复嵌套美元污染（$$$formula$$$）和纯CJK display 块。
        #    合法 display 上面已折成独占行 $$...$$，这里只清"非 display 行"里的 $$，否则 mathtext 崩。
        def _looks_like_formula(s: str) -> bool:
            """有 LaTeX 命令、数字或 ASCII 字母/运算符 → 是公式"""
            return bool('\\' in s or re.search(r'[0-9a-zA-Z+\-*/=<>^_]', s))

        _lines = []
        for _ln in t.split('\n'):
            _s = _ln.strip()
            if _s.startswith('$$') and _s.endswith('$$') and len(_s) > 4:
                inner = _s[2:-2].strip()
                # ★修复A：$$$formula$$$ → 去掉多余一层 $（由 \[$formula$\] 预处理叠 $$ 造成）
                if (inner.startswith('$') and inner.endswith('$')
                        and len(inner) > 2 and '$' not in inner[1:-1]):
                    inner = inner[1:-1].strip()
                # ★修复B：纯CJK/标点（无公式特征）→ 转普通文字行，不喂给 mathtext（防 ¤）
                if inner and not _looks_like_formula(inner):
                    _lines.append(inner)          # 当普通文本行
                elif inner:
                    _lines.append(f'$${inner}$$') # 合法 display 行
                else:
                    _lines.append('')             # 空公式 → 删
            else:
                _lines.append(_ln.replace('$$', ' '))    # 行内残留 $$ → 删
        t = '\n'.join(_lines)
        # ★修复：只清空的单美元对（如 $ $），不碰双美元定界符 $$
        t = re.sub(r'(?<!\$)\$(?!\$)[ \t]*\$(?!\$)', ' ', t)

        # --- CJK 字体：解题图用幼圆(手写体·小狗感)，雅黑兜底防生僻字缺字 ---
        HAND_PATH = r'C:\Windows\Fonts\SIMYOU.TTF'   # 幼圆（老大选定）
        cjk_path = None
        for p in [HAND_PATH, r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\msyhbd.ttc',
                  r'C:\Windows\Fonts\simhei.ttf', r'C:\Windows\Fonts\simsun.ttc']:
            if os.path.exists(p):
                cjk_path = p
                break
        # 注册幼圆并取其字体名，放进 sans-serif 首位 → matplotlib 主绘制路径按字逐个回退(缺字落雅黑)
        hand_name = None
        if os.path.exists(HAND_PATH):
            try:
                fm.fontManager.addfont(HAND_PATH)
                hand_name = fm.FontProperties(fname=HAND_PATH).get_name()
            except Exception:
                hand_name = None

        # ====== 版式参数：大字号 + 窄图（手机按宽缩放，图越窄字越大）+ 公式比正文大 ======
        FW = 6.4          # 图宽（英寸），窄 → 手机上字大
        ML = 0.42         # 左边距
        TEXT_FS = 20      # 正文字号
        HEAD_FS = 22      # 小节标题
        DISP_FS = 27      # 独立公式（★比正文大）
        ROW_H = 0.84      # 每"视觉行"高（放宽行距，别太挤）
        DISP_H = 2.0      # 每个独立公式占约两行高（公式更舒展）
        BLANK_H = 0.5     # 空行
        TOP_PAD = 0.58
        BOT_PAD = 0.48
        PAGE_MAX_H = 12.5  # 单张图最大高度，超了分页发多张
        USABLE = FW - 2 * ML
        CJK_W = TEXT_FS / 72.0 * 1.04      # 一个中文字宽（英寸）
        MAX_UNITS = max(6.0, USABLE / CJK_W)  # 每行容纳的"宽度单位"

        # --- 文本按宽换行：$...$ 视为不可拆原子，CJK=1单位、ASCII≈0.56单位 ---
        def _wrap_text(content: str) -> list:
            atoms, i = [], 0
            for m in re.finditer(r'\$[^$]*\$', content):
                if m.start() > i:
                    atoms.extend(list(content[i:m.start()]))
                atoms.append(content[m.start():m.end()])  # 行内公式不拆
                i = m.end()
            if i < len(content):
                atoms.extend(list(content[i:]))

            def _u(a: str) -> float:
                if a.startswith('$'):
                    return max(1.0, (len(a) - 2) * 0.42)   # 行内公式估宽（收紧些，少把句子切碎）
                return 1.0 if ord(a) > 0x2000 else 0.56
            lines, cur, cw = [], '', 0.0
            for a in atoms:
                u = _u(a)
                if cur and cw + u > MAX_UNITS:
                    lines.append(cur)
                    cur, cw = '', 0.0
                cur += a
                cw += u
            if cur:
                lines.append(cur)
            return lines or ['']

        _head_re = re.compile(
            r'^(第[一二三四五六七八九十\d]+步|步骤\s*\d|解[:：]|解答[:：]'
            r'|\d{1,2}\s*[.、)）]|[①②③④⑤⑥⑦⑧⑨⑩])'
        )

        # --- 解析每行 → 扁平"视觉行"列表 (kind, content, is_head, height) ---
        flat = []
        for line in t.split('\n'):
            s = line.strip()
            if not s:
                flat.append(('blank', '', False, BLANK_H))
            elif s.startswith('$$') and s.endswith('$$') and len(s) > 4:
                flat.append(('display', s[2:-2].strip(), False, DISP_H))
            else:
                head = bool(_head_re.match(s))
                for j, vl in enumerate(_wrap_text(s)):
                    flat.append(('text', vl, head and j == 0, ROW_H))

        # --- 按"步骤开头"切成块：一个步骤连同它后面的公式算一整块，块内绝不跨页拆 ---
        #     （治"上一张图讲到一半 / 步骤的文字和它的公式被劈到两张图"。关键：新块只在
        #     步骤标题行(1./2)/第X步…)处开始，步骤间的空行和公式都吸附到当前步骤块里）
        def _has_content(b):
            return any(r[0] != 'blank' for r in b)
        blocks, cur_blk = [], []
        for row in flat:
            if row[0] == 'blank':
                if cur_blk:
                    cur_blk.append(row)        # 块内空行保留作行距
                continue
            if row[2] and _has_content(cur_blk):   # 步骤标题 + 当前块已有内容 → 开新块
                while cur_blk and cur_blk[-1][0] == 'blank':
                    cur_blk.pop()
                blocks.append(cur_blk)
                cur_blk = [row]
            else:
                cur_blk.append(row)
        if cur_blk:
            while cur_blk and cur_blk[-1][0] == 'blank':
                cur_blk.pop()
            blocks.append(cur_blk)

        # --- 分页：整块打包，块间留一空行，块不跨页（单块超高才独占一页） ---
        pages, cur_pg, cur_h = [], [], TOP_PAD + BOT_PAD
        for blk in blocks:
            bh = sum(r[3] for r in blk)
            sep = BLANK_H if cur_pg else 0.0
            if cur_pg and cur_h + sep + bh > PAGE_MAX_H:
                pages.append(cur_pg)
                cur_pg, cur_h = [], TOP_PAD + BOT_PAD
                sep = 0.0
            if sep:
                cur_pg.append(('blank', '', False, BLANK_H))
                cur_h += BLANK_H
            cur_pg.extend(blk)
            cur_h += bh
        if cur_pg:
            pages.append(cur_pg)
        if not pages:
            pages = [[('text', '', False, ROW_H)]]

        # --- 渲染一页 ---
        _sans = ['Microsoft YaHei', 'SimHei', 'Heiti TC', 'DejaVu Sans']
        if hand_name:
            _sans = [hand_name] + _sans   # 幼圆首位，缺字逐个回退到雅黑
        rc = {
            'font.family': 'sans-serif',
            'font.sans-serif': _sans,
            'axes.unicode_minus': False,
            'mathtext.fontset': 'stix',
        }

        PAPER = '#fbf6e9'   # 暖米色草稿纸底
        RULE = '#ece3cf'    # 草稿纸横线（很淡）
        def _render_page(rows) -> bytes:
            page_h = max(2.2, sum(r[3] for r in rows) + TOP_PAD + BOT_PAD)
            with matplotlib.rc_context(rc):
                fig, ax = plt.subplots(figsize=(FW, page_h))
                ax.set_xlim(0, FW)
                ax.set_ylim(0, page_h)
                ax.axis('off')
                fig.patch.set_facecolor(PAPER)
                ax.set_facecolor(PAPER)
                # 横线改成跟着内容走：每行文字下方画一条、每个公式下方画一条 → 文字始终坐在线上
                try:
                    renderer = fig.canvas.get_renderer()
                except Exception:
                    renderer = None
                cjk_fp = fm.FontProperties(fname=cjk_path, size=TEXT_FS) if cjk_path else None
                y = page_h - TOP_PAD
                for kind, content, is_head, h in rows:
                    if kind == 'blank':
                        y -= BLANK_H
                        continue
                    if kind == 'display':
                        placed = None
                        try:
                            placed = ax.text(FW / 2, y, f'${content}$',
                                             fontsize=DISP_FS, ha='center', va='top',
                                             color='#0b0b0b', transform=ax.transData)
                            # 公式太宽 → 自动缩字号以适配窄图，避免撑宽整张图
                            if renderer is not None:
                                w_in = placed.get_window_extent(renderer).width / fig.dpi
                                if w_in > USABLE:
                                    placed.set_fontsize(max(14, DISP_FS * USABLE / w_in * 0.95))
                        except Exception:
                            if placed is not None:
                                try:
                                    placed.remove()
                                except Exception:
                                    pass
                            ax.text(FW / 2, y, content, fontsize=TEXT_FS, ha='center',
                                    va='top', fontproperties=cjk_fp, color='#555555',
                                    transform=ax.transData)
                        ax.axhline(y - DISP_H + 0.22, color=RULE, lw=0.8, zorder=0)  # 公式下方一条线（公式占约两行高）
                        y -= DISP_H
                    else:  # text 视觉行
                        fs = HEAD_FS if is_head else TEXT_FS
                        clr = '#1f3a5c' if is_head else '#222222'
                        placed_t = None
                        try:
                            placed_t = ax.text(ML, y, content, fontsize=fs, ha='left', va='top',
                                               fontweight='bold' if is_head else 'normal',
                                               color=clr, transform=ax.transData)
                            # ★关键：行内有 $ 就强制解析一次，坏公式在这里抛(而非 savefig 崩整图)
                            if renderer is not None and '$' in content:
                                placed_t.get_window_extent(renderer)
                        except Exception:
                            if placed_t is not None:
                                try:
                                    placed_t.remove()
                                except Exception:
                                    pass
                            safe = re.sub(r'\$', '', content)   # 去掉所有 $ → 纯文字画出，不连累整张图
                            ax.text(ML, y, safe, fontsize=fs, ha='left', va='top',
                                    fontproperties=cjk_fp,
                                    fontweight='bold' if is_head else 'normal',
                                    color=clr, transform=ax.transData)
                        ax.axhline(y - 0.58, color=RULE, lw=0.8, zorder=0)  # 这行文字坐落的横线（行距已放宽）
                        y -= ROW_H
                buf = BytesIO()
                fig.savefig(buf, format='png', dpi=200, bbox_inches='tight',
                            facecolor=PAPER, edgecolor='none', pad_inches=0.22)
                plt.close(fig)
                buf.seek(0)
                return buf.getvalue()

        # ★per-page 异常保护：单页崩溃只跳过那页，其余页正常发（不因一个坏公式炸整张图）
        results = []
        for _pg in pages:
            try:
                results.append(_render_page(_pg))
            except Exception as _e:
                logger.warning(f"[KaoyanMath] 渲染单页失败（已跳过）: {_e!r}")
        return results

    @staticmethod
    def _clean_meme(text: str) -> str:
        return re.sub(r"&&\w+&&", "", text or "")

    @staticmethod
    def _strip_latex(text: str) -> str:
        """防御：把模型偶尔输出的 LaTeX 转成可读纯文本。多轮运行处理嵌套结构。"""

        # 命令名(不含反斜杠) → 替换文本；'' = 删命令名只留其后内容。
        # ★完整 token 查表，根除 str.replace 前缀冲突（\le咬\left、\right咬\rightarrow、\text咬\textrm）。
        SYM = {
            # 无内容的样式/定位/修饰：删命令、留内容
            'displaystyle': '', 'textstyle': '', 'scriptstyle': '', 'scriptscriptstyle': '',
            'textrm': '', 'normalsize': '', 'large': '', 'small': '', 'tiny': '',
            'nonumber': '', 'notag': '', 'mathrm': '', 'text': '', 'mathbf': '', 'mathit': '',
            'mathbb': '', 'mathcal': '', 'mathfrak': '', 'mathsf': '', 'mathtt': '',
            'boldsymbol': '', 'bm': '', 'vec': '', 'hat': '', 'bar': '', 'tilde': '',
            'dot': '', 'ddot': '', 'overline': '', 'underline': '', 'widehat': '', 'widetilde': '',
            'overbrace': '', 'underbrace': '', 'overrightarrow': '', 'overleftarrow': '',
            'label': '', 'ref': '', 'eqref': '',
            'left': '', 'right': '', 'middle': '',        # ★ 完整匹配，不再被 \le/\right 误伤
            'quad': ' ', 'qquad': ' ',
            # 积分/求和/乘积/常数
            'iiint': '∫∫∫', 'iint': '∫∫', 'oint': '∮', 'int': '∫', 'sum': '∑', 'prod': '∏',
            'infty': '∞',
            # 函数名
            'arctan': 'arctan', 'arcsin': 'arcsin', 'arccos': 'arccos', 'arccot': 'arccot',
            'tanh': 'tanh', 'cosh': 'cosh', 'sinh': 'sinh', 'coth': 'coth',
            'tan': 'tan', 'cos': 'cos', 'sin': 'sin', 'cot': 'cot', 'sec': 'sec', 'csc': 'csc',
            'exp': 'exp', 'ln': 'ln', 'log': 'log',
            'limsup': 'limsup', 'liminf': 'liminf', 'lim': 'lim',
            'max': 'max', 'min': 'min', 'sup': 'sup', 'inf': 'inf',
            'det': 'det', 'gcd': 'gcd', 'rank': 'rank',
            # 希腊小写
            'varepsilon': 'ε', 'epsilon': 'ε', 'vartheta': 'θ', 'theta': 'θ',
            'varpi': 'π', 'pi': 'π', 'varrho': 'ρ', 'rho': 'ρ', 'varsigma': 'ς', 'sigma': 'σ',
            'varphi': 'φ', 'phi': 'φ', 'varnothing': '∅',
            'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'zeta': 'ζ', 'eta': 'η',
            'iota': 'ι', 'kappa': 'κ', 'lambda': 'λ', 'mu': 'μ', 'nu': 'ν', 'xi': 'ξ',
            'tau': 'τ', 'upsilon': 'υ', 'chi': 'χ', 'psi': 'ψ', 'omega': 'ω',
            'partial': '∂', 'nabla': '∇',
            # 希腊大写
            'Gamma': 'Γ', 'Delta': 'Δ', 'Theta': 'Θ', 'Lambda': 'Λ', 'Xi': 'Ξ', 'Pi': 'Π',
            'Sigma': 'Σ', 'Upsilon': 'Υ', 'Phi': 'Φ', 'Psi': 'Ψ', 'Omega': 'Ω',
            # 运算/关系/集合/逻辑
            'times': '×', 'div': '÷', 'cdot': '·', 'ast': '*', 'pm': '±', 'mp': '∓',
            'leq': '≤', 'le': '≤', 'geq': '≥', 'ge': '≥', 'neq': '≠', 'ne': '≠',
            'approx': '≈', 'cong': '≅', 'equiv': '≡', 'sim': '~', 'simeq': '≃', 'propto': '∝',
            'perp': '⊥', 'parallel': '∥', 'notin': '∉', 'in': '∈',
            'cup': '∪', 'cap': '∩', 'emptyset': '∅',
            'supseteq': '⊇', 'supset': '⊃', 'subseteq': '⊆', 'subset': '⊂',
            'forall': '∀', 'exists': '∃', 'nexists': '∄', 'neg': '¬',
            'oplus': '⊕', 'otimes': '⊗', 'circ': '∘', 'll': '≪', 'gg': '≫',
            'langle': '⟨', 'rangle': '⟩', 'lVert': '‖', 'rVert': '‖', 'lvert': '|', 'rvert': '|',
            'cdots': '···', 'ldots': '···', 'dots': '···', 'vdots': '⋮', 'ddots': '⋱',
            # 几何/占位/杂符号（不补的话未知命令会被删成空洞，如 \square→e^() 漏掉占位框）
            'square': '□', 'Box': '□', 'blacksquare': '■', 'triangle': '△', 'triangledown': '▽',
            'star': '★', 'bigstar': '★', 'diamond': '◇', 'diamondsuit': '◇', 'bullet': '•',
            'angle': '∠', 'measuredangle': '∠', 'degree': '°', 'prime': '′',
            'cdotp': '·', 'bigcirc': '○', 'odot': '⊙',
            # 箭头（完整名匹配，不再怕 left/right 误删）
            'Leftrightarrow': '⟺', 'iff': '⟺', 'leftrightarrow': '↔',
            'Rightarrow': '⇒', 'Leftarrow': '⇐', 'rightarrow': '→', 'leftarrow': '←',
            'to': '→', 'gets': '←', 'mapsto': '↦', 'uparrow': '↑', 'downarrow': '↓',
            # 结构裸命令（\sqrt{} 在结构步骤已处理，这里收尾裸 \sqrt）
            'sqrt': '√',
        }

        def _once(t: str) -> str:
            # 0 预处理：flash 降级时有时省略反斜杠（输出 frac{}{} 而不是 \frac{}{}）
            #   给常见结构命令补上 \，防止后续步骤无法匹配、大括号被直接展开产生乱码
            for _cmd in ('dfrac', 'tfrac', 'cfrac', 'frac', 'sqrt'):
                t = re.sub(rf'(?<![\\A-Za-z]){re.escape(_cmd)}(?=\{{)', rf'\\{_cmd}', t)
            t = re.sub(r'(?<![\\A-Za-z])begin(?=\{)', r'\\begin', t)
            t = re.sub(r'(?<![\\A-Za-z])end(?=\{)', r'\\end', t)

            # 1 去数学界定符，保留内容
            t = re.sub(r'\$\$(.+?)\$\$', r'\1', t, flags=re.DOTALL)
            t = re.sub(r'\$([^\$\n]{1,300}?)\$', r'\1', t)
            t = re.sub(r'\\\((.+?)\\\)', r'\1', t, flags=re.DOTALL)
            t = re.sub(r'\\\[(.+?)\\\]', r'\1', t, flags=re.DOTALL)

            # 2 删除环境标记
            t = re.sub(r'\\begin\{[^{}]{1,30}\}', '', t)
            t = re.sub(r'\\end\{[^{}]{1,30}\}', '', t)

            # 3 dfrac/tfrac/cfrac 归一化 → \frac
            t = t.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac').replace('\\cfrac', '\\frac')

            # 4 核心数学结构：^{} _{} \sqrt{} \frac{}{} 循环处理嵌套
            #   ★必须在「通用命令替换」之前，否则 \frac/\sqrt 会被当未知命令删掉
            # 4.0 空下标/上标兜底：模型记忆重写时偶尔漏内容写成 _{}，step 8 会把 {} 吃掉留裸 _；
            #     提前换成可见占位，让 |_(?) 比 |_  更能暴露问题
            t = t.replace('_{}', '_(?)').replace('^{}', '^(?)')
            for _inner in range(6):
                _t_prev = t
                t = re.sub(r'\^\{([^{}]{1,80})\}', r'^(\1)', t)
                t = re.sub(r'_\{([^{}])\}', r'_\1', t)             # 单字符下标：x_1 → x_1
                t = re.sub(r'_\{([^{}]{2,80})\}', r'_(\1)', t)    # 多字符下标：\lim_{x\to0} → lim_(x→0)
                t = re.sub(r'\\sqrt\{([^{}]{1,120})\}', r'√(\1)', t)
                t = re.sub(r'\\frac\{([^{}]{1,120})\}\{([^{}]{1,120})\}', r'(\1)/(\2)', t)
                t = re.sub(r'\\frac\s*([0-9A-Za-z])\s*([0-9A-Za-z])', r'(\1)/(\2)', t)  # \frac1n 无括号简写
                if t == _t_prev:
                    break

            # 5 LaTeX 强制换行 \\ → 换行（在通用命令替换前，避免 \\([A-Za-z]+) 误吃后续）
            t = t.replace('\\\\', '\n')

            # 6 ★通用命令名替换：完整 token 查表，未知命令删除。物理上根除前缀冲突。
            t = re.sub(r'\\([A-Za-z]+)', lambda m: SYM.get(m.group(1), ''), t)

            # 7 非字母命令（上一步 \\([A-Za-z]+) 匹配不到的）：间距/转义
            for cmd in ('\\,', '\\;', '\\:', '\\!'):
                t = t.replace(cmd, '')
            t = (t.replace('\\|', '‖').replace('\\{', '{').replace('\\}', '}')
                  .replace('\\#', '#').replace('\\%', '%').replace('\\&', '&'))

            # 8 展开孤立大括号（一层）
            t = re.sub(r'\{([^{}]*)\}', r'\1', t)

            return t

        t = text
        for _ in range(3):
            prev = t
            t = _once(t)
            if t == prev:
                break
        return t

    @staticmethod
    def _strip_markdown(text: str) -> str:
        """剥掉模型偶尔违规吐的 Markdown：**加粗**、### 标题、--- 分隔线、> 引用，QQ 不渲染会显出原符号。"""
        t = text or ""
        t = t.replace("**", "").replace("__", "")
        t = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)          # ### 标题
        t = re.sub(r"(?m)^\s*-{3,}\s*$", "", t)               # --- 分隔线
        t = re.sub(r"(?m)^\s*>\s?", "", t)                    # > 引用
        return t

    @staticmethod
    def _strip_marker_residue(text: str) -> str:
        """防御性清残骸：任何 [[...]] 机器标记、行尾空方括号 []/【】（旧 [[KM]] 法的遗留，治日志里那个莫名的 []）。"""
        t = text or ""
        t = re.sub(r"\[\[.*?\]\]", "", t, flags=re.DOTALL)    # 任意 [[...]] 残留
        t = re.sub(r"(?m)^\s*[\[【]\s*[\]】]\s*$", "", t)      # 整行空括号
        t = re.sub(r"\s*[\[【]\s*[\]】]\s*$", "", t)           # 行尾空括号
        return t

    @filter.on_decorating_result(priority=DECORATE_PRIORITY)
    async def process_study_result(self, event: AstrMessageEvent, *args, **kwargs):
        caller = event.get_extra(STUDY_FLAG)
        if not caller:
            return  # 非学习轮 → 完全不碰，陪聊照常
        event.set_extra(STUDY_FLAG, None)  # 防重复处理

        result = event.get_result()
        if result is None or not result.chain:
            return

        full = self._clean_meme("".join(c.text for c in result.chain if isinstance(c, Plain)))
        if not full.strip():
            return

        # ★ v0.7 图片渲染：响应含 ≥ RENDER_FORMULA_THRESHOLD 个 $...$ 公式时转图片模式
        formula_cnt = self._count_math_envs(full)
        if formula_cnt >= RENDER_FORMULA_THRESHOLD:
            try:
                opening, body, closing = self._split_for_render(full)
                imgs = self._render_math_image(body or full)
                if not imgs:
                    raise ValueError("渲染返回空")
                # 开场白/收尾用文字发：把残留 LaTeX/Markdown 转成 QQ 可读（避免气泡里出现 $0/0$）
                _clean_txt = lambda s: self._strip_markdown(self._strip_latex(self._strip_marker_residue(s))).strip()
                opening = _clean_txt(opening) if opening else ""
                closing = _clean_txt(closing) if closing else ""
                tmp_dir = os.environ.get('TEMP') or os.environ.get('TMP') or os.path.dirname(__file__)
                if opening:
                    await self.context.send_message(
                        event.unified_msg_origin, MessageChain([Plain(opening)])
                    )
                _total_kb = 0
                for _i, _b in enumerate(imgs):
                    tmp_path = os.path.join(tmp_dir, f"kaoyan_{int(time.time() * 1000)}_{_i}.png")
                    with open(tmp_path, 'wb') as _f:
                        _f.write(_b)
                    _total_kb += len(_b) // 1024
                    await self.context.send_message(
                        event.unified_msg_origin,
                        MessageChain([Image(file=tmp_path)])
                    )
                if closing:
                    await self.context.send_message(
                        event.unified_msg_origin, MessageChain([Plain(closing)])
                    )
                event.clear_result()
                logger.info(f"[KaoyanMath] 图片渲染发送 ({formula_cnt} 公式, {len(imgs)} 张图, {_total_kb}KB)")
                _km_q = event.get_extra("_km_question") or ""
                _km_ph = event.get_extra("_km_pagehint") or ""
                _km_mt = event.get_extra("_km_methods") or []
                try:
                    _log_t = asyncio.create_task(
                        self._log_study_deferred(event.unified_msg_origin, _km_q, _km_ph, _km_mt)
                    )
                    self._log_tasks.add(_log_t)
                    _log_t.add_done_callback(self._log_tasks.discard)
                except RuntimeError:
                    pass
                return
            except Exception as _img_err:
                logger.warning(f"[KaoyanMath] 图片渲染失败，降级文字: {_img_err}", exc_info=True)

        # 清洗（顺序：去机器标记残骸 → LaTeX 转可读 → 去 Markdown → 抹旧三块标记）
        visible = self._strip_marker_residue(full)
        visible = self._strip_latex(visible)            # ★现在主力转换：模型用 LaTeX，这里转成 e^(sin x) 等
        visible = self._strip_markdown(visible)
        visible = re.sub(_END_RE, "", re.sub(_START_RE, "", visible)).strip()
        # 收尾：压掉连续空行（≥3 个换行 → 2 个），避免分段插件切出空气泡
        visible = re.sub(r"\n{3,}", "\n\n", visible).strip()
        if not visible:
            visible = self._strip_latex(full).strip() or full

        result.chain[:] = [Plain(visible)]
        result.use_t2i_ = False                         # 不要框架二次转图
        # ★v0.6.1：不再设 __splitter_processed —— 交给 splitter 按 ≤4 段均衡切+节流发（公式独占行不会被斩）

        # 异步记学习档案（确定性取讲/页 + 聚焦命名考点），fire-and-forget 不卡发送
        question = event.get_extra("_km_question") or ""
        page_hint = event.get_extra("_km_pagehint") or ""
        methods = event.get_extra("_km_methods") or []
        try:
            t = asyncio.create_task(
                self._log_study_deferred(event.unified_msg_origin, question, page_hint, methods)
            )
            self._log_tasks.add(t)
            t.add_done_callback(self._log_tasks.discard)
        except RuntimeError:
            pass  # 无事件循环（极少），跳过记档案不影响发答案
        logger.info(f"[KaoyanMath] {event.unified_msg_origin} 学习轮发送 {len(visible)}字，已异步记档案")

    # ==================== 每晚 8 点：当天学习总结（模块 C） ====================

    def _already_pushed_today(self, date: str, umo: str) -> bool:
        """查询某用户今天是否已推送过总结（持久化去重，防实例重建后重复推）。"""
        try:
            conn = sqlite3.connect(STUDY_DB_PATH)
            c = conn.execute(
                "SELECT 1 FROM study_log WHERE date=? AND umo=? AND summary='__PUSHED__' LIMIT 1",
                (date, umo)
            )
            result = c.fetchone() is not None
            conn.close()
            return result
        except Exception as e:
            logger.error(f"[KaoyanMath] 查询已推送标记失败：{e}")
            return False

    def _mark_pushed(self, date: str, umo: str):
        """标记某用户今天的总结已推送（写入持久化标记）。"""
        try:
            conn = sqlite3.connect(STUDY_DB_PATH)
            conn.execute(
                "INSERT OR IGNORE INTO study_log (date, ts, umo, kaodian, jiang, page, tixing, summary) "
                "VALUES (?, ?, ?, '', '', '', '', '__PUSHED__')",
                (date, time.time(), umo)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"[KaoyanMath] 标记已推送失败：{e}")

    async def _summary_loop(self):
        """后台循环：每晚 SUMMARY_HOUR 点，把当天学习记录凝练成口诀卡推给对应用户。
        持久化去重（查库），防实例重建后重复推。循环体加异常保护，避免单轮错误让任务静默退出。"""
        while True:
            try:
                await asyncio.sleep(SUMMARY_CHECK_INTERVAL)
                now = datetime.now()
                today = now.strftime("%Y-%m-%d")
                if now.hour == SUMMARY_HOUR:
                    # 对每位用户检查是否已推送（查库，不依赖内存 set）
                    for qq in ALLOWED_USERS.keys():
                        umo = f"小金毛:FriendMessage:{qq}"
                        if not self._already_pushed_today(today, umo):
                            try:
                                await self._do_daily_summary_single(today, qq)
                                self._mark_pushed(today, umo)
                            except Exception as e:
                                logger.error(f"[KaoyanMath] {today} {qq} 总结执行失败：{e}")
                # 清理内存去重 set（虽然现在主要靠库，但保留兼容）
                if len(self._summarized_dates) > 10:
                    self._summarized_dates = set(sorted(self._summarized_dates)[-5:])
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"[KaoyanMath] summary_loop 单轮异常(已忽略继续): {e}")

    async def _do_daily_summary_single(self, today: str, qq: str):
        """为单个用户生成并推送当天学习总结。"""
        from collections import Counter
        caller = ALLOWED_USERS.get(qq, "老大")
        umo = f"小金毛:FriendMessage:{qq}"

        rows = self._fetch_day(today, umo)
        if not rows:
            logger.info(f"[KaoyanMath] {today} {caller} 无学习记录，跳过")
            return

        cnt = Counter(r["kaodian"] for r in rows if r.get("kaodian"))
        yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
        y_rows = self._fetch_day(yesterday, umo)
        y_kaodian = list(dict.fromkeys(r["kaodian"] for r in y_rows if r.get("kaodian")))[:3]

        summary = await self._llm_summarize(rows, cnt, y_kaodian, caller)
        if not summary:
            logger.warning(f"[KaoyanMath] {today} {caller} 总结生成为空，不推送")
            return

        summary = self._strip_latex(summary)  # 兜底去 LaTeX
        # D3：追加盲区提醒
        weak = self._weak_hint(umo, caller)
        if weak:
            summary = summary.rstrip() + weak

        chain = MessageChain().message(summary)
        chain.use_t2i_ = False
        try:
            ok = await self.context.send_message(umo, chain)
        except Exception as e:
            logger.error(f"[KaoyanMath] {caller} 总结发送失败：{e}")
            return
        logger.info(f"[KaoyanMath] {today} {caller} 学习总结已推送：{len(rows)}题，send={ok}")

    async def _do_daily_summary(self, today: str):
        """每晚总结：对每位主人(ALLOWED_USERS)分别按各自 umo 取当天记录、各自生成、各推各的。
        严格分人——两位主人的题目、口诀卡、推送对象都独立，绝不混。
        【已废弃】此方法保留向后兼容，新逻辑用 _do_daily_summary_single 单独推送。"""
        for qq in ALLOWED_USERS.keys():
            await self._do_daily_summary_single(today, qq)

    async def _llm_summarize(self, rows: list, cnt, y_kaodian: list, caller: str = "老大") -> str:
        lines = [
            f"- {r.get('kaodian','?')}｜第{r.get('jiang','?')}讲 P.{r.get('page','?')}"
            f"｜{r.get('tixing','')}｜{r.get('summary','')}"
            for r in rows
        ]
        learned = "\n".join(lines)
        top = "、".join(f"{k}(问了{v}次)" for k, v in cnt.most_common(3)) or "（无突出高频）"
        yesterday = "、".join(y_kaodian) if y_kaodian else "（无）"
        prompt = SUMMARY_PROMPT.format(caller=caller, n=len(rows), learned=learned, top=top, yesterday=yesterday)

        provider = (self.context.get_provider_by_id(SUMMARY_PROVIDER_ID)
                    or self.context.get_provider_by_id(CLASSIFY_PROVIDER_ID))
        if not provider:
            logger.error("[KaoyanMath] 找不到总结用 provider")
            return ""
        try:
            resp = await provider.text_chat(
                prompt=prompt, session_id=f"小金毛:FriendMessage:{OWNER_QQ}",
                contexts=[], func_tool=None,
            )
            return (resp.completion_text or "").strip()
        except Exception as e:
            logger.error(f"[KaoyanMath] 总结 LLM 调用失败：{e}")
            return ""
