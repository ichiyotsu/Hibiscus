# Hibiscus Dev.4：语聊优先、通用能力保留

**候选版；数据、代码和离线合同测试已准备。GPU 训练与真实部署结果需另记，不能把数据准备、损失下降或模拟 API 当作模型提升。**

## Dev.3 复盘与设计

Dev.3 的 42 条/10 步试验仅生成六组诊断对照。实际候选保住 100 元预算答案和 94 的算术答案，但两条日常对话截断，一条“不想听处理方案”的对话仍给出建议。Dev.2 在预算问题上曾给出 200 元。故 Dev.4 不盲目继承旧适配器：从训练兼容的 GPT-OSS-20B 基础出发，重新训练 rank8/alpha16；对话重心是自然短答、尊重用户的控制权、纠正后的上下文、三轮以上延迟记忆、口语转写理解和能力边界。保留算数、代码、格式、事实不确定性和工具错误回归。ASR、TTS、VAD 和数字人是独立产品模块，文字微调不声称实现这些功能。

## 四个参考项目：吸收契约，不复制数据/品牌

| 来源 | 核对与使用 |
| --- | --- |
| [Chinese Chatbot Corpus](https://github.com/codemayq/chinese-chatbot-corpus) | 聚合仓标 Apache-2.0，README 自述非商业整理；八种来源含社交平台、影视字幕、QQ群来源不明文本，另有短信等。不能把仓库许可证当成全部语料的权利证明。**未下载、未训练、未分发聚合数据**。借鉴统一格式和来源分类，不把多轮对话粗暴拆成孤立问答。 |
| [原始 ChatterBot Corpus](https://github.com/gunthercox/chatterbot-corpus) | BSD-3-Clause；可作为后续审核候选，而不是直接导入所有数据。需逐文档核查来源、许可范围、隐私和质量并保留许可声明。目前入训 0 条。 |
| [OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) | Apache-2.0 代码；模块化语音、语言模型、数字人、手动/双工打断。参考：口语转写、纠正和暂停不抢答；本候选不加载它的模型、音频或头像。 |
| [NextChat](https://github.com/ChatGPTNextWeb/NextChat) / [Open WebUI](https://github.com/open-webui/open-webui) | 前者 MIT；后者 [Open WebUI License](https://github.com/open-webui/open-webui/blob/main/LICENSE) 有品牌限制。在模型侧仅借鉴本地 API、历史消息、明确模型来源的接口理念，不复制任何代码、界面、样例聊天或品牌。 |

### 高质量技能参考与落地

[Hugging Face Skills](https://github.com/huggingface/skills)（项目约 11.6k stars，非单项评分，2026-12-25 核查）中的 [trl-training](https://github.com/huggingface/skills/blob/main/skills/trl-training/SKILL.md)、数据集与社区评估能力；[TRL SFT](https://huggingface.co/docs/trl/en/sft_trainer) 的 conversational prompt/completion 与 completion-only loss；[GPT-OSS base card](https://huggingface.co/unsloth/gpt-oss-20b)（Apache-2.0）；[OpenAI Harmony](https://github.com/openai/harmony) 模型原生模板。落实为固定数据许可和谱系、训练前实测 label mask、保留原始上下文、配对评估、截断不得通过、失败不升级。**没有安装/执行来历未核实的社区 skill 或启动 HF Jobs**。技能是实验工作流；不是直接塞进权重的脚本。

## 数据与复现

- `train-dev4.jsonl`：64 条原创虚构中文对话/通用能力样例，8 类均衡；含 19 条多轮、8 条三轮以上长记忆。无用户私人聊天、邮箱、手机号、账号、真实个人记忆，无第三方语料或模型输出抄录。
- 训练时再从 Dev.2 的 code/math/tool use/uncertainty/instruction/safety 各选4条（24），从 Dev.3 emotion/continuity/natural/preference 各2条（8）：合计 96 条。全量 export 不意味着每次短训练都接触全部96条，记录实际步数。
- `holdout-dev4.jsonl`：24 条独立冻结诊断，另保留 Dev.2/3 的 30 条 rubric 与 Dev.1 16 条关键词诊断，共70条；不是生产 benchmark。保持 train-only replay；新旧所有训练/评估检查 exact overlap、字符 5-gram、unique family。
- 未来扩大到 300–1000 前需独立公开/授权来源逐条准入、语义去重、隐私过滤及分组切分；创建真正隔离的私有合成 benchmark。不将公开 heldout 变成 SFT 或偏好样例。DPO 留待对照评测充分后单独做，不把任意“短”答案当优选。
- 离线运行（stdlib）：

```bash
python gpt-oss-dev4/audit.py --sft-output dev4-sft.jsonl --holdout-output dev4-holdout.jsonl
python gpt-oss-dev4/test_dev4.py
python gpt-oss-dev4/api_probe.py --self-test
```

## 有界 GPU 试验

仅在确认既有 included T4 配额、总授权额度仍足、无新增付费/Token 和 60GB 私有 Drive 项目空间时执行。会话限制为 ≤20分钟且 ≤0.8 existing CU（实时 UI 费率换算；任一到限停止并断开）。单 T4 free VRAM≥14GiB、临时磁盘≥35GB。依赖沿用此前实际验证版本，见 `pilot.py`/requirements。模型名称与实际 HF revision 固定记录，源代码 commit 固定。训练器每个 optimizer step 检查时间；最多20步，8个真实 batch 核验 masking，训练后只保存该次 adapter、tokenizer、训练和评估元数据（预计 <0.8GB）。不自动上传/删除/覆盖任何 Drive 文件。实际运行请在独立 notebook 逐步检查（不在旧 Dev.3 notebook 覆盖）。

```bash
python gpt-oss-dev4/pilot.py --confirm-included-t4 --expected-commit <40-character-commit> --session-start-epoch <timestamp-before-connect/setup> --output /content/hibiscus-dev4-candidate --max-steps 20
```

仅固定 8 条对子级诊断：同 base/Dev.4、同模板、512 个新 token、每次生成有超时限制；无 final 终止标记就记录待评估，不保留推理。输出 `heldout_results.json`，失步或时间不足明确记录。模型训练和推理环境不同，不另下全量权重，不自动合并 GGUF。用户 60GB Drive 仅保存独立 adapter 和校验哈希；迁移前检查剩余项目空间。

```bash
python gpt-oss-dev4/review_dev4.py --outputs heldout_results.json blind review.json key.json
# 评审填三项 0/1、critical true/false；key 评审结束再开
python gpt-oss-dev4/review_dev4.py --outputs heldout_results.json report review.json key.json
```

实际候选必须与 base、Dev.3 在同一冻结集分别比较，长上下文/数值/格式不回退，无截断和严重失败、自然对话 paired wins > losses，独立通用能力复核与私有 benchmark 通过后才讨论晋升。任何 pilot 都不自动宣称已部署或通用模型升级。

## TokiChat API 合同

本阶段保持 TokiChat 模型来源/会话身份/会话历史明确，实际后台仅在用户配置的授权地址接入。OpenAI-compatible 模型列表与 chat completions JSON contract：`api_probe.py --self-test` 使用离线假的 transport 验证参数；只有本机已起真实服务时 `--base-url http://127.0.0.1:PORT/v1 --model MODEL` 才进行回环请求，拒绝外部 URL、凭据和重定向；一条 fixture 不是完整流式/模型质量验证。Dev.3/Dev.4 均未提供公开稳定 API，没有模拟冒充真实服务。真正 ASR/TTS/头像服务另行评估。
