# Awesome AI Tools

<p align="center"><img src="assets/banner.svg" width="100%" alt="Awesome AI Tools: 800+ tools, models and learning resources in 19 categories"></p>

> A curated, community-maintained directory of 800+ AI tools, models and learning resources in 19 categories.

This list has been maintained since 2023. It covers assistants, coding tools, agents, model APIs, local and open-source AI, image, video and audio generation, and the infrastructure and learning material around them.

Every entry is one line: a link to the official site and a plain description of what the tool does. Entries are sorted alphabetically inside each subsection, so position says nothing about quality. Nobody pays to be listed, and no link carries a referral or tracking code.

Well-known products that have shut down or been absorbed are recorded in the [AI Graveyard](AI_GRAVEYARD.md).

⭐ If this list saves you time, a star helps other people find it.

**Jump to:** [Start here](#start-here) · [Models by provider](#models-by-provider) · [Contents](#contents) · [Benchmarks](#benchmarks--leaderboards) · [Recently added](#recently-added) · [Add a tool](#contributing) · [AI Graveyard](AI_GRAVEYARD.md)

## Start here

New to the field? These are widely used starting points in each area. They are named in alphabetical order, not ranked, and each is described in its category.

- **Chat assistants:** ChatGPT, Claude, Google Gemini, Microsoft Copilot — see [AI Assistants & Chatbots](#ai-assistants--chatbots)
- **Search and research:** Elicit, NotebookLM, Perplexity — see [AI Search & Research](#ai-search--research)
- **Coding:** Claude Code, Codex, GitHub Copilot, Grok Build (formerly Cursor) — see [Coding & Development](#coding--development)
- **Agents and automation:** LangGraph, Model Context Protocol (MCP), n8n, OpenClaw — see [Agents & Automation](#agents--automation)
- **Model APIs:** Hugging Face, OpenRouter — see [Foundation Models & APIs](#foundation-models--apis)
- **Comparing models:** Arena (formerly LMArena), Artificial Analysis, SWE-bench — see [Foundation Models & APIs](#foundation-models--apis)
- **Running models yourself:** ComfyUI, LM Studio, Ollama, Open WebUI — see [Open-Source & Local AI](#open-source--local-ai)
- **Images:** Adobe Firefly, FLUX, GPT Image, Midjourney — see [Image Generation & Editing](#image-generation--editing)
- **Video:** Gemini Omni, Kling AI, Runway, Seedance — see [Video Generation & Editing](#video-generation--editing)
- **Audio and voice:** ElevenLabs, Suno, Whisper — see [Audio, Music & Voice](#audio-music--voice)
- **Learning:** 3Blue1Brown, DeepLearning.AI, fast.ai — see [Education & Learning](#education--learning)

## Models by provider

The current models from each major provider. Names change often, so follow each provider's link for the latest list, and use the [benchmarks and leaderboards](#benchmarks--leaderboards) to compare them. Prices and context sizes aren't listed because they change too fast.

**OpenAI** · [Model list](https://developers.openai.com/api/docs/models)

- Text and reasoning: GPT-6.3 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna
- Image and audio: GPT-Image-2.6 (Sunburst and Flare), GPT-Live-1.2, GPT-Realtime-2.1
- Open weights: gpt-oss-120b, gpt-oss-20b
- In this list: ChatGPT, OpenAI API Platform, Codex

**Anthropic** · [Model list](https://platform.claude.com/docs/en/about-claude/models/overview)

- Text and reasoning: Claude Fable 5.2, Claude Opus 5.6, Claude Sonnet 5.6, Claude Haiku 5.5
- Limited availability: Claude Mythos 5.2
- In this list: Claude, Claude Developer Platform, Claude Code

**Google** · [Model list](https://aistudio.google.com/docs/models)

- Text and reasoning: Gemini 4 Carbon, Gemini 4 Neon, Gemini 4 Hydrogen
- Image, video and audio: Nano Banana 3 (images), Gemini Omni 1.2 Flash (video), Lyria 4 (music)
- Open weights: Gemma 4
- In this list: Google Gemini, Google AI Studio, Google Antigravity

**Microsoft**

- In-house: MAI family, for example MAI-Thinking-1 and MAI-Code-1
- Partner models: OpenAI and Anthropic models inside Copilot
- Open weights: Phi-4 family
- In this list: Microsoft Copilot, Microsoft Foundry, GitHub Copilot

**Meta** · [Model list](https://dev.meta.ai)

- Text and reasoning: Muse Wonder, Muse Spark 1.3, Muse Ember
- Image and video: Muse Image 2, Muse Video 2
- Open weights: Muse Glimmer 1.5 and Muse Spark Open (reported as open-weight); Llama 4 from the earlier generation
- In this list: Meta AI, Meta Muse models and Meta Model API, Llama Models (Meta)

**SpaceXAI (formerly xAI)** · [Model list](https://docs.grok.com/docs/models)

- Text and reasoning: Grok 4.7, Grok 4.6, Grok 4.5
- Image, video and audio: Grok Imagine Image 2.0, Grok Imagine Video 1.5, Grok Voice 3.0
- In this list: Grok, Grok API, Grok Build (formerly Cursor)

**Mistral AI** · [Model list](https://docs.mistral.ai/models/overview)

- Text and reasoning: Mistral Large 4 (public preview), Mistral 5 Nano and Mistral 5 Flash (public preview), Mistral Small 4
- In this list: Vibe (formerly Le Chat), Mistral Studio and API

**Amazon** · [Model list](https://aws.amazon.com/nova/models/)

- Text and reasoning: Nova 2 Lite
- Speech and embeddings: Nova 2.5 Sonic, Nova Multimodal Embeddings
- In this list: Amazon Nova, Amazon Bedrock, Kiro

**DeepSeek** · [Model list](https://api-docs.deepseek.com/quick_start/pricing)

- Text and reasoning: DeepSeek V4 Pro, DeepSeek V4.1 Flash
- In this list: DeepSeek, DeepSeek Platform

**Alibaba (Qwen)** · [Announcement](https://www.alibabacloud.com/press-room/alibaba-unveils-qwen4-max)

- Text and reasoning: Qwen4-Max (API only)
- Open weights: Qwen3.8-Max (reported as open-weight); smaller Qwen4 models announced
- In this list: Qwen Chat, QwenCloud / Alibaba Cloud Model Studio, Qwen open-weight models

**Moonshot AI (Kimi)** · [Model list](https://platform.kimi.ai/docs/pricing/chat)

- Text and reasoning: Kimi K3, Kimi K3.1 Pro, Kimi K3.2 Flash
- Open weights: Kimi K3
- In this list: Kimi, Kimi API Platform

**Zhipu AI (Z.ai)** · [Model list](https://docs.z.ai/guides/overview/pricing)

- Text and reasoning: GLM-5.4, GLM-5.3, GLM-5.3-Flash, GLM-5.3-FlashX
- In this list: Z.ai

**MiniMax** · [Release notes](https://platform.minimax.io/docs/release-notes/models)

- Text and reasoning: MiniMax M4
- Image, video and audio: Hailuo 3.0 (video), H3 Image, Music-3.0, Speech-2.8
- Open weights: MiniMax M4
- In this list: MiniMax, Hailuo AI

**ByteDance** · [Model list](https://seed.bytedance.com/en/models)

- Text and reasoning: Seed 2.1 Pro, Seed 2.1 Turbo
- Image, video, audio and 3D: Seedream 5.5 (images), Seedance 2.5 (video), Seed Audio 1.5, Seed3D 3.0
- In this list: Doubao, ByteDance Seed models

**Baidu** · from press coverage

- Text and reasoning: ERNIE 5.5 Flash (preview), ERNIE 5.1
- In this list: ERNIE

**Tencent** · from press coverage

- Text and reasoning: Hy4, under the Tencent Hy name (formerly Hunyuan)
- Open weights: Hy4 preview was released as open source
- In this list: Tencent Hy (Hunyuan)

**Xiaomi**

- Text and reasoning: MiMo-V2.5 and V2.5-Pro
- Open weights: MiMo-V2.6 series (reported)
- In this list: Xiaomi MiMo

## Contents

<table>
<tr>
<td align="center" width="33%"><a href="#ai-assistants--chatbots"><img src="assets/icons/assistants.svg" width="48" height="48" alt=""></a><br><a href="#ai-assistants--chatbots"><b>AI Assistants &amp; Chatbots</b></a><br><sub>24 entries</sub></td>
<td align="center" width="33%"><a href="#ai-search--research"><img src="assets/icons/search-research.svg" width="48" height="48" alt=""></a><br><a href="#ai-search--research"><b>AI Search &amp; Research</b></a><br><sub>20 entries</sub></td>
<td align="center" width="33%"><a href="#foundation-models--apis"><img src="assets/icons/models-apis.svg" width="48" height="48" alt=""></a><br><a href="#foundation-models--apis"><b>Foundation Models &amp; APIs</b></a><br><sub>76 entries</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="#coding--development"><img src="assets/icons/coding.svg" width="48" height="48" alt=""></a><br><a href="#coding--development"><b>Coding &amp; Development</b></a><br><sub>55 entries</sub></td>
<td align="center" width="33%"><a href="#agents--automation"><img src="assets/icons/agents.svg" width="48" height="48" alt=""></a><br><a href="#agents--automation"><b>Agents &amp; Automation</b></a><br><sub>76 entries</sub></td>
<td align="center" width="33%"><a href="#open-source--local-ai"><img src="assets/icons/local-oss.svg" width="48" height="48" alt=""></a><br><a href="#open-source--local-ai"><b>Open-Source &amp; Local AI</b></a><br><sub>27 entries</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="#image-generation--editing"><img src="assets/icons/image.svg" width="48" height="48" alt=""></a><br><a href="#image-generation--editing"><b>Image Generation &amp; Editing</b></a><br><sub>85 entries</sub></td>
<td align="center" width="33%"><a href="#video-generation--editing"><img src="assets/icons/video.svg" width="48" height="48" alt=""></a><br><a href="#video-generation--editing"><b>Video Generation &amp; Editing</b></a><br><sub>55 entries</sub></td>
<td align="center" width="33%"><a href="#audio-music--voice"><img src="assets/icons/audio.svg" width="48" height="48" alt=""></a><br><a href="#audio-music--voice"><b>Audio, Music &amp; Voice</b></a><br><sub>58 entries</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="#writing--content"><img src="assets/icons/writing.svg" width="48" height="48" alt=""></a><br><a href="#writing--content"><b>Writing &amp; Content</b></a><br><sub>33 entries</sub></td>
<td align="center" width="33%"><a href="#productivity--collaboration"><img src="assets/icons/productivity.svg" width="48" height="48" alt=""></a><br><a href="#productivity--collaboration"><b>Productivity &amp; Collaboration</b></a><br><sub>27 entries</sub></td>
<td align="center" width="33%"><a href="#design--creative-tools"><img src="assets/icons/design.svg" width="48" height="48" alt=""></a><br><a href="#design--creative-tools"><b>Design &amp; Creative Tools</b></a><br><sub>11 entries</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="#data-analytics--business"><img src="assets/icons/data-business.svg" width="48" height="48" alt=""></a><br><a href="#data-analytics--business"><b>Data, Analytics &amp; Business</b></a><br><sub>22 entries</sub></td>
<td align="center" width="33%"><a href="#education--learning"><img src="assets/icons/education.svg" width="48" height="48" alt=""></a><br><a href="#education--learning"><b>Education &amp; Learning</b></a><br><sub>122 entries</sub></td>
<td align="center" width="33%"><a href="#llmops--infrastructure"><img src="assets/icons/infra.svg" width="48" height="48" alt=""></a><br><a href="#llmops--infrastructure"><b>LLMOps &amp; Infrastructure</b></a><br><sub>60 entries</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="#security-safety--detection"><img src="assets/icons/security.svg" width="48" height="48" alt=""></a><br><a href="#security-safety--detection"><b>Security, Safety &amp; Detection</b></a><br><sub>18 entries</sub></td>
<td align="center" width="33%"><a href="#hardware--robotics"><img src="assets/icons/hardware.svg" width="48" height="48" alt=""></a><br><a href="#hardware--robotics"><b>Hardware &amp; Robotics</b></a><br><sub>56 entries</sub></td>
<td align="center" width="33%"><a href="#specialized--industry-tools"><img src="assets/icons/specialized.svg" width="48" height="48" alt=""></a><br><a href="#specialized--industry-tools"><b>Specialized &amp; Industry Tools</b></a><br><sub>6 entries</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="#directories-communities--resources"><img src="assets/icons/directories.svg" width="48" height="48" alt=""></a><br><a href="#directories-communities--resources"><b>Directories, Communities &amp; Resources</b></a><br><sub>12 entries</sub></td>
</tr>
</table>

**Also on this page:** [Recently added](#recently-added) · [AI Graveyard](#ai-graveyard) · [Contributing](#contributing) · [Editorial policy](#editorial-policy) · [Disclaimer](#disclaimer) · [Acknowledgments](#acknowledgments) · [License](#license)

**Tags:** `open source` means the source code is published under an open-source license; `self-hosted` means it is designed to run on your own machine or server. Tags are added only where this could be verified, so a missing tag does not mean a tool is closed.

## AI Assistants & Chatbots

<img src="assets/icons/assistants.svg" width="28" height="28" align="absmiddle" alt=""> *General-purpose assistants and chat apps.*

**In this section:** [General assistants](#general-assistants) · [Companions & characters](#companions--characters) · [Chatbot builders](#chatbot-builders)

### General assistants

- [Apple Intelligence](https://www.apple.com/apple-intelligence/) - Apple's built-in AI features and Siri assistant across iPhone, iPad, Mac, Apple Watch and Vision Pro.
- [Brave Leo](https://brave.com/leo/) - Assistant built into the Brave browser for summarizing pages and answering questions with a privacy focus.
- [ChatGPT](https://chatgpt.com) - General-purpose AI assistant from OpenAI for chat, writing, coding, research, image creation and agentic tasks.
- [Claude](https://claude.ai) - AI assistant from Anthropic for writing, analysis, coding and working with documents, on web, desktop and mobile.
- [DeepSeek](https://chat.deepseek.com) - Chat assistant from Chinese lab DeepSeek, built on its reasoning-capable language models.
- [Doubao](https://www.doubao.com) - ByteDance's consumer AI assistant app, widely used in China.
- [ERNIE](https://ernie.baidu.com) - Baidu's assistant and foundation model family, focused on Chinese-language and multimodal use.
- [Google Gemini](https://gemini.google.com) - Google's AI assistant for chat, research, image and video creation, integrated with Google apps and services.
- [Grok](https://grok.com) - SpaceXAI's assistant (formerly from xAI) with real-time access to X posts, available at grok.com and inside X.
- [Kimi](https://www.kimi.com) - Moonshot AI's assistant for long-document work, search, coding and agent tasks.
- [Krater](https://krater.ai) - Single app giving access to chat, image, audio and video models from multiple providers.
- [Meta AI](https://www.meta.ai) - Meta's assistant, available as an app and website and inside WhatsApp, Instagram, Messenger and Meta glasses.
- [Microsoft Copilot](https://copilot.com) - Microsoft's assistant for chat, search and image creation, with a version integrated into Microsoft 365 apps.
- [Poe](https://poe.com) - Quora's app for chatting with many AI models and community-built bots through one subscription.
- [Qwen Chat](https://chat.qwen.ai) - Alibaba's chat assistant for the Qwen model family, with coding, search and multimodal features.
- [Slashspace](https://www.slashspace.ai) - Desktop AI canvas for research with branching chats, side-by-side model comparison and locally stored workspaces.
- [Vibe (formerly Le Chat)](https://chat.mistral.ai) - Mistral AI's assistant and agent for chat, work automation and coding, on the web and as a CLI and editor extension; previously called Le Chat.

### Companions & characters

- [Character.AI](https://character.ai) - Platform for chatting with user-created AI characters and role-play personas.
- [DoaCam](https://doacam.com) - Browser-based AI companion with a 3D avatar that uses the camera and voice for real-time conversation and remembers past chats.
- [Replika](https://replika.com) - Companion chatbot app that keeps a persistent persona and memory of past conversations.

### Chatbot builders

- [AnveVoice](https://anvevoice.app) - Embeddable voice assistant for websites that can navigate pages, fill forms and click elements for visitors.
- [Dialogflow (Conversational Agents)](https://cloud.google.com/dialogflow) - Google Cloud service for building text and voice conversational agents with flows, intents and generative models.
- [Keiki](https://onkeiki.com) - Platform for deploying a customer-facing AI agent over iMessage and other messaging channels, with a shared inbox for human takeover.
- [Rasa](https://rasa.com) - Platform and open-source framework for building text and voice conversational assistants.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## AI Search & Research

<img src="assets/icons/search-research.svg" width="28" height="28" align="absmiddle" alt=""> *Answer engines and tools for finding, reading and citing sources.*

**In this section:** [Answer engines](#answer-engines) · [Papers & literature](#papers--literature) · [Summarizers & reading](#summarizers--reading)

### Answer engines

- [Kagi Assistant](https://kagi.com/assistant) - Assistant inside the Kagi search subscription that lets you choose among several models grounded in Kagi search.
- [Liner](https://getliner.com) - AI search engine for students and researchers with cited answers and a browser extension for highlighting pages.
- [Perplexity](https://www.perplexity.ai) - Answer engine that searches the web and responds with cited summaries and follow-up research.
- [Wolfram Alpha](https://www.wolframalpha.com) - Computational knowledge engine that answers factual and mathematical queries with computed results and worked steps.

### Papers & literature

- [arXiv](https://arxiv.org) - Open-access preprint server where most machine learning and AI research papers first appear.
- [CiteMe](https://citeme.app) - Citation generator that searches scholarly databases and formats references in many styles, with browser and word-processor add-ons.
- [Connected Papers](https://www.connectedpapers.com) - Builds a visual graph of papers related to a starting paper.
- [Consensus](https://consensus.app) - Search engine that answers research questions with summaries drawn from peer-reviewed papers.
- [Elicit](https://elicit.com) - Finds academic papers and extracts data into tables to support literature and systematic reviews.
- [GetPaperFast](https://www.getpaperfast.com) - Summarizes research papers and exports the summaries in multiple languages.
- [International Journal of Machine Learning and Cybernetics](https://www.springer.com/journal/13042) - Peer-reviewed Springer journal publishing research on machine learning, cybernetics and intelligent systems.
- [Journal of Artificial Intelligence Research](https://www.jair.org/index.php/jair) - Open-access, peer-reviewed journal publishing research across all areas of artificial intelligence.
- [ResearchRabbit](https://www.researchrabbit.ai) - Maps related papers and authors from a seed collection to help explore a research field.
- [SciSpace](https://scispace.com) - Research workspace for searching papers, chatting with PDFs and extracting data for literature reviews.
- [Scite](https://scite.ai) - Shows how papers have been cited, classifying citations as supporting, contrasting or mentioning.
- [Semantic Scholar](https://www.semanticscholar.org) - Academic search engine from the Allen Institute for AI with paper summaries and citation context.

### Summarizers & reading

- [Archivarix Tube Search](https://tube.archivarix.net) - Search engine over archived YouTube videos, including removed ones, with generated summaries, transcripts and an MCP server.
- [ChatPDF](https://www.chatpdf.com) - Lets you ask questions about an uploaded PDF and get answers with page references.
- [NotebookLM](https://notebooklm.google.com) - Google's research notebook that answers questions from your uploaded sources and creates audio and visual overviews.
- [SummaryTube](https://summarytube.com) - Web tool that summarizes YouTube videos into short text overviews.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Foundation Models & APIs

<img src="assets/icons/models-apis.svg" width="28" height="28" align="absmiddle" alt=""> *Model developers, their developer platforms, and services for calling many models through one API.*

**In this section:** [Model developers](#model-developers) · [Inference platforms & model hubs](#inference-platforms--model-hubs) · [Gateways & routers](#gateways--routers) · [Benchmarks & leaderboards](#benchmarks--leaderboards) · [Model comparison & pricing](#model-comparison--pricing) · [Specialized AI APIs](#specialized-ai-apis)

### Model developers

- [Amazon Nova](https://aws.amazon.com/nova/) - Amazon's own foundation models for reasoning, speech and multimodal embeddings, available through Amazon Bedrock.
- [Anthropic](https://www.anthropic.com) - AI safety company that develops the Claude family of models and the Claude apps and developer platform.
- [ByteDance Seed models](https://seed.bytedance.com/en/) - ByteDance's research group and model lineup spanning language, video, image, audio and 3D generation.
- [Claude Developer Platform](https://platform.claude.com) - Anthropic API and console for building applications and agents with Claude models.
- [Claude model family](https://platform.claude.com/docs/en/about-claude/models/overview) - Anthropic's large language models, offered in tiers that trade capability against speed and cost.
- [Cohere](https://cohere.com) - Enterprise AI company offering generation, embedding, reranking, document parsing and transcription models via API and private deployment.
- [DeepSeek Platform](https://platform.deepseek.com) - DeepSeek's API platform for its chat and reasoning models, with OpenAI-compatible endpoints.
- [Gemini Enterprise Agent Platform (formerly Vertex AI)](https://cloud.google.com/vertex-ai) - Google Cloud platform for building, deploying and governing AI agents and applications on Gemini and partner models.
- [Gemini model family](https://aistudio.google.com/docs/models) - Google's multimodal foundation models for text, code, images, audio and video, available through Google's apps and APIs.
- [Google AI](https://ai.google) - Google's hub for its AI models, products, research and responsible-AI principles.
- [Google AI Studio](https://aistudio.google.com) - Browser-based workspace and API key console for prototyping with Gemini and other Google models.
- [Google DeepMind](https://deepmind.google) - Google's AI research lab behind the Gemini models, AlphaFold and AlphaGo.
- [Grok API](https://docs.grok.com) - Developer API for Grok language, image, video and voice models.
- [Kimi API Platform](https://platform.kimi.ai) - Moonshot AI's developer platform for the Kimi model family.
- [Meta Muse models and Meta Model API](https://dev.meta.ai) - Meta's developer site and API for its Muse family of language, image, video and voice models.
- [MiniMax](https://www.minimax.io) - Chinese AI company offering text, speech, music and video models through its API platform.
- [Mistral AI](https://mistral.ai) - Paris-based AI company that develops open-weight and commercial language, audio and document models.
- [Mistral Studio and API](https://docs.mistral.ai) - Mistral's developer platform and API for building applications, agents and workflows on its models.
- [OpenAI](https://openai.com) - AI research company that develops the GPT model family, ChatGPT, Codex and a developer API.
- [OpenAI API Platform](https://platform.openai.com) - Developer platform for building applications with OpenAI text, image, audio and realtime models.
- [QwenCloud / Alibaba Cloud Model Studio](https://www.qwencloud.com) - Alibaba Cloud's API platform for Qwen and other models, with pay-as-you-go and subscription token plans.
- [SpaceXAI (formerly xAI)](https://x.ai) - AI company behind the Grok assistant and models, now part of SpaceX.
- [Tencent Hy (Hunyuan)](https://hunyuan.tencent.com) - Tencent's family of language, 3D, video and translation models, with open-weight releases.
- [Xiaomi MiMo](https://mimo.xiaomi.com) - Xiaomi's family of language, multimodal and speech models with an API platform and open-weight releases.
- [Z.ai](https://z.ai) - International assistant and developer platform for Zhipu's GLM language, vision and coding models.

### Inference platforms & model hubs

- [Amazon Bedrock](https://aws.amazon.com/bedrock/) - AWS managed service for running inference and building agents on foundation models from many providers.
- [Cerebras](https://www.cerebras.ai) - Maker of wafer-scale AI chips that also runs a cloud API for high-speed inference on open and partner models.
- [Clarifai](https://www.clarifai.com) - Platform for building, deploying and running vision, language and audio models through one API.
- [DeepInfra](https://deepinfra.com) - Serverless inference API for open-weight language, embedding, image and speech models.
- [fal](https://fal.ai) - Inference platform specialized in generative media, serving image, video and audio models through fast APIs.
- [Fireworks AI](https://fireworks.ai) - Inference cloud for serving and fine-tuning open-weight language, image and audio models at low latency.
- [Google Cloud AI](https://cloud.google.com/products/ai) - Google Cloud's AI portfolio, including Vertex AI and APIs for vision, speech, language and translation.
- [Groq (GroqCloud)](https://groq.com) - Inference cloud known for very fast token generation on open-weight models through an OpenAI-compatible API.
- [Hugging Face](https://huggingface.co) - Platform for hosting and discovering open models, datasets and demo apps, with libraries and inference services around them.
- [Microsoft Foundry](https://ai.azure.com) - Microsoft's platform for building AI applications and agents with models from OpenAI, Anthropic, Meta, Microsoft and others.
- [NVIDIA NIM (build.nvidia.com)](https://build.nvidia.com) - NVIDIA's catalog of hosted model APIs and downloadable inference microservices for language, vision, speech and science models. `self-hosted`
- [Replicate](https://replicate.com) - Platform for running and publishing open models through a simple API, with a large community model catalog.
- [Together AI](https://www.together.ai) - Cloud platform for running, fine-tuning and deploying open-weight models through serverless APIs and dedicated GPU clusters.

### Gateways & routers

- [Bifrost](https://github.com/maximhq/bifrost) - Open-source, OpenAI-compatible LLM gateway written in Go with multi-provider routing, failover, usage controls and MCP support. `open source` `self-hosted`
- [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers) - Hugging Face service that routes requests for Hub models to partner inference providers through one API and bill.
- [LiteLLM](https://github.com/BerriAI/litellm) - Open-source Python SDK and proxy server that exposes many model providers behind one OpenAI-compatible interface. `open source` `self-hosted`
- [Manifest](https://manifest.build) - Open-source LLM router that sends each agent request to the cheapest capable model, built for OpenClaw and OpenAI-compatible agents. `open source` `self-hosted`
- [OmniRoute](https://github.com/diegosouzapw/OmniRoute) - Self-hostable AI gateway with cascading fallback and load balancing across OpenAI, Anthropic, Google and local model providers.
- [OpenRouter](https://openrouter.ai) - Unified API and marketplace for calling hundreds of models from many providers with one key and automatic routing.
- [Portkey](https://portkey.ai) - AI gateway and control plane for routing, guardrails, caching and observability across model providers.
- [SkillBoss](https://skillboss.co) - OpenAI-compatible gateway that routes requests to models from multiple providers through one API.
- [Vercel AI Gateway](https://vercel.com/docs/ai-gateway) - Hosted gateway giving one endpoint for many model providers, with routing, fallbacks and usage observability.

### Benchmarks & leaderboards

Rankings change every few weeks, so these are links to live leaderboards rather than copied scores.

- [ARC Prize Leaderboard](https://arcprize.org/leaderboard) - Leaderboard for the ARC-AGI benchmarks, which test how well AI systems solve novel reasoning puzzles, shown with cost per task.
- [Arena (formerly LMArena)](https://arena.ai) - Public platform that ranks AI models through anonymous side-by-side comparisons voted on by users.
- [Artificial Analysis](https://artificialanalysis.ai) - Independent benchmarking site comparing AI models and API providers on quality, speed and price.
- [Epoch AI Benchmarks](https://epoch.ai/benchmarks) - Database of benchmark results for leading AI models, combining evaluations Epoch runs itself with external data.
- [HELM](https://crfm.stanford.edu/helm/) - Stanford's Holistic Evaluation of Language Models, a framework and set of leaderboards evaluating models across many scenarios and metrics.
- [LiveBench](https://livebench.ai) - Benchmark built to limit contamination from training data, with a public leaderboard of model results.
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard) - Leaderboard comparing text-embedding models across retrieval, classification, clustering and other tasks.
- [OpenRouter Rankings](https://openrouter.ai/rankings) - Ranks language models by real-world usage, measured in tokens processed through OpenRouter; a popularity signal rather than a quality score.
- [Scale Labs Leaderboards](https://labs.scale.com/leaderboard) - Scale AI's leaderboards ranking models on frontier, agentic and safety benchmarks.
- [SWE-bench](https://www.swebench.com) - Benchmark and public leaderboards testing whether AI systems can resolve real issues from open-source GitHub repositories.
- [Terminal-Bench](https://www.tbench.ai) - Benchmark and leaderboard measuring how well AI agents complete tasks in a command-line environment.
- [Vals AI](https://www.vals.ai) - Independent evaluations and leaderboards ranking models on professional tasks in fields such as finance, law and software.

### Model comparison & pricing

- [AI Models Catalog](https://github.com/i-need-token/ai-models) - Structured YAML catalog of AI models and providers with pricing, context windows, modalities and capabilities.
- [HandyAI](https://handyai.tools) - Browser-based token counter and API cost calculator for Claude, GPT and Gemini models.
- [Price Per Token](https://pricepertoken.com) - Compares LLM API pricing across providers, with token counters, cost calculators and benchmark data.

### Specialized AI APIs

- [AssemblyAI](https://www.assemblyai.com) - Speech AI API for transcription, speaker labeling and audio understanding, aimed at developers building voice products.
- [AWS AI Services](https://aws.amazon.com/machine-learning/ai-services/) - Amazon's managed APIs for speech, text, vision, translation and document analysis, alongside Bedrock and SageMaker.
- [Exa](https://exa.ai) - Web search API designed for AI applications and agents, returning full page content and semantic matches.
- [Foundry Tools (formerly Azure AI services)](https://azure.microsoft.com/en-us/products/ai-foundry/tools) - Microsoft's prebuilt APIs for vision, speech, language, translation and document processing.
- [Iteration Layer](https://iterationlayer.com) - APIs for document data extraction, image transformation and generation of images, documents and spreadsheets.
- [Keenable](https://keenable.ai) - Web search index built for AI agents, offering search and page fetch through an API, CLI and MCP server.
- [Perplexity API Platform](https://docs.perplexity.ai) - Perplexity's developer APIs for web-grounded agents, search results and embeddings.
- [Repustate](https://www.repustate.com) - Multilingual sentiment analysis and text analytics API.
- [Sightengine](https://sightengine.com) - Content moderation API that detects nudity, violence, text and AI-generated media in images and video.
- [Tavily](https://www.tavily.com) - Search, extract and crawl API that supplies real-time web results to AI agents.
- [Tavus](https://www.tavus.io) - API for building real-time conversational video agents and personalized avatar videos.
- [TextRazor](https://www.textrazor.com) - Text analysis API for entity extraction, topic classification and relation detection.
- [Wit.ai](https://wit.ai) - Meta-owned API for extracting intents and entities from text and speech in chat and voice apps.
- [You.com](https://you.com) - Web search, research and answer APIs for AI agents and enterprises, from the company behind the You.com answer engine.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Coding & Development

<img src="assets/icons/coding.svg" width="28" height="28" align="absmiddle" alt=""> *Editors, coding agents, app builders and code-quality tools.*

**In this section:** [AI editors & IDE assistants](#ai-editors--ide-assistants) · [Coding agents & CLIs](#coding-agents--clis) · [App & website builders](#app--website-builders) · [Code review, testing & QA](#code-review-testing--qa) · [Developer utilities](#developer-utilities)

### AI editors & IDE assistants

- [Cate](https://github.com/0-AI-UG/cate) - Open-source desktop IDE that arranges editors, terminals, browsers and coding-agent panels on an infinite zoomable canvas. `open source`
- [Devin Desktop (formerly Windsurf)](https://devin.ai/desktop) - Agentic code editor from Cognition, previously called Windsurf, that pairs a local coding agent with the Devin cloud agent.
- [GitHub Copilot](https://github.com/features/copilot) - Coding assistant for editors, the terminal and GitHub itself, offering completions, chat and an agent that works on issues and pull requests.
- [GoCodeo](https://www.gocodeo.com) - VS Code extension with a coding agent that builds, tests and deploys full-stack apps.
- [Grok Build (formerly Cursor)](https://cursor.com) - AI code editor based on VS Code with codebase-aware chat, autocomplete and agents that edit across files; renamed from Cursor in late 2026 after SpaceX acquired its maker.
- [IntelliCode](https://visualstudio.microsoft.com/services/intellicode/) - Visual Studio feature that ranks IntelliSense completions using models trained on open-source code.
- [JetBrains AI (AI Assistant and Junie)](https://www.jetbrains.com/ai/) - AI features for JetBrains IDEs, combining an in-editor assistant with Junie, a coding agent that also runs as a CLI.
- [Kiro](https://kiro.dev) - Agentic IDE and CLI from AWS built around spec-driven development, with specs, hooks and steering files guiding its agents.
- [Tabnine](https://www.tabnine.com) - Enterprise coding assistant with code completion and agents that can run in private or air-gapped deployments.
- [Zed](https://zed.dev) - Open-source, GPU-accelerated code editor written in Rust with built-in AI agents, edit prediction and real-time collaboration. `open source`

### Coding agents & CLIs

- [Aider](https://aider.chat) - Open-source command-line pair programmer that edits files in a local Git repository and commits its changes. `open source`
- [Amp](https://ampcode.com) - Coding agent for the terminal and editors, originally built at Sourcegraph and now developed by an independent company.
- [Atomic Agent](https://github.com/AtomicBot-ai/atomic-agent) - Command-line and terminal-UI coding agent that runs open-weight models locally through llama.cpp, with MCP support and local memory. `open source` `self-hosted`
- [Bernstein](https://github.com/sipyourdrink-ltd/bernstein) - Orchestrator that schedules and coordinates multiple CLI coding agents with quality gates and cost tracking. `open source`
- [Claude Code](https://claude.com/product/claude-code) - Agentic coding tool from Anthropic that reads a codebase, edits files and runs commands from the terminal, IDE, desktop app or web.
- [Cline](https://cline.bot) - Open-source coding agent for VS Code, JetBrains, the terminal and desktop that plans and applies changes with user approval. `open source`
- [Codex](https://openai.com/codex/) - OpenAI coding agent that writes, runs and reviews code from a CLI, IDE extension, the ChatGPT apps or the cloud.
- [Devin](https://devin.ai) - Autonomous software engineering agent from Cognition that plans, writes, tests and submits code changes in a cloud workspace.
- [Dorothy](https://github.com/Charlie85270/Dorothy) - Desktop app for running several AI coding agents in parallel with automations and a Kanban board. `open source`
- [Factory (Droids)](https://factory.ai) - Enterprise platform of coding agents called Droids that handle tasks across the terminal, IDE and team workflows.
- [Google Antigravity](https://antigravity.google) - Google's agentic development platform, with a desktop app, CLI and SDK for running and supervising multiple coding agents.
- [goose](https://github.com/aaif-goose/goose) - Open-source, extensible local agent for coding and automation tasks, governed by the Linux Foundation's Agentic AI Foundation. `open source`
- [Kilo Code](https://kilo.ai) - Open-source coding agent for VS Code, JetBrains, the web and the terminal that works with models from many providers. `open source`
- [LoopTroop](https://github.com/looptroop-ai/LoopTroop) - Local open-source GUI that plans coding tickets with a multi-model council and runs them as isolated tasks with retry loops on OpenCode. `open source` `self-hosted`
- [OpenCode](https://opencode.ai) - Open-source coding agent for the terminal, desktop and IDE that connects to models from any provider. `open source`
- [poorcoder](https://github.com/vgrichina/poorcoder) - Bash scripts for using web-based AI assistants in a terminal coding workflow. `open source`
- [Warp](https://www.warp.dev) - Terminal reworked as an agentic development environment where developers run and supervise coding agents locally and in the cloud. `open source`

### App & website builders

- [AppDeploy](https://appdeploy.ai) - Deploys apps described to an MCP-capable assistant, hosting frontend and backend and returning a live URL.
- [Berrry](https://berrry.app) - Turns Twitter posts and Reddit content into small generated web apps.
- [Bolt.new](https://bolt.new) - In-browser builder from StackBlitz that generates, runs and deploys web applications from prompts using WebContainers.
- [Durable](https://durable.com) - Generates a small-business website from a short prompt, with built-in CRM, booking and search visibility tools.
- [Framer](https://www.framer.com) - Visual website builder with AI page generation, translation and text rewriting.
- [Kleap](https://kleap.co) - Website builder that generates a complete, editable site or app from a plain-language description.
- [Lovable](https://lovable.dev) - Chat-driven builder that generates and hosts full-stack web applications, with code synced to GitHub.
- [MyVibe](https://www.myvibe.so) - Hosting service for publishing projects built with AI coding tools such as Claude Code.
- [Replit](https://replit.com) - Browser-based development platform whose agent builds, runs and deploys full applications from natural-language instructions.
- [v0](https://v0.app) - Vercel's builder that turns prompts into working web applications and user interfaces deployable on Vercel.

### Code review, testing & QA

- [agent-qa](https://github.com/vostride/agent-qa) - QA harness that runs natural-language web and mobile tests with an agent that retains memory between runs.
- [CodeRabbit](https://www.coderabbit.ai) - Automated reviewer that comments on pull requests with line-level findings and suggested fixes.
- [Greptile](https://www.greptile.com) - Pull-request reviewer that indexes the whole codebase to find bugs and explain them in review comments.
- [OpenRabbit](https://github.com/aryanbrite/openrabbit) - Self-hosted AI reviewer for GitHub pull requests that runs inside GitHub Actions. `open source` `self-hosted`
- [OrcaCode Review](https://github.com/Continuum-AI-Corp/orca-code-review) - GitHub Action that posts AI review findings inline on pull requests and can fail the check on high-severity issues. `open source`
- [Qodo](https://www.qodo.ai) - Code-quality platform offering automated pull-request review and test generation for teams.
- [Snyk Code](https://snyk.io/product/snyk-code/) - Static analysis tool that finds security vulnerabilities in code and suggests fixes, built on the DeepCode engine.
- [squirrelscan](https://squirrelscan.com) - Website audit tool for coding agents that checks SEO, performance, security and accessibility and returns fixes via CLI or MCP.

### Developer utilities

- [AI Context Linter](https://github.com/MrDwarf7/ai-context-linter) - GitHub Action that lints AI coding context files such as CLAUDE.md, .cursorrules and AGENTS.md for security and structural problems. `open source`
- [AI SDK](https://ai-sdk.dev) - Open-source TypeScript toolkit for building AI applications and agents with a unified API across model providers. `open source`
- [ai-i18n](https://github.com/i18n-actions/ai-i18n) - GitHub Action that translates i18n files such as XLIFF and JSON with LLM providers, with glossary support and change detection. `open source`
- [Antigravity Link](https://github.com/cafeTechne/antigravity-link-extension) - Extension that mirrors Google Antigravity chat sessions to a phone and exposes a local HTTP API and MCP tools. `open source`
- [Codeflash](https://www.codeflash.ai) - Finds faster versions of Python code and verifies them with tests and benchmarks before proposing changes.
- [Havoptic](https://havoptic.com) - Release tracker that aggregates changelogs for AI coding tools such as Cursor, Codex CLI and Gemini CLI.
- [Markstream](https://github.com/Simon-He95/markstream-vue) - Streaming Markdown renderer for AI chat interfaces with Vue, React, Svelte and Angular bindings plus Mermaid, KaTeX and code highlighting. `open source`
- [onUI](https://github.com/onllm-dev/onUI) - Browser extension and MCP server for annotating web UI elements and sending the feedback to coding agents. `open source`
- [Poirot](https://github.com/LeonardoCardoso/Poirot) - Mac app for browsing local Claude Code sessions, exploring diffs and re-running commands offline. `open source`
- [SourceAI](https://sourceai.dev) - Generates code in a chosen programming language from a plain-language description.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Agents & Automation

<img src="assets/icons/agents.svg" width="28" height="28" align="absmiddle" alt=""> *Agent frameworks, ready-made agents and the tooling around them.*

**In this section:** [Agent frameworks](#agent-frameworks) · [Personal & general-purpose agents](#personal--general-purpose-agents) · [OpenClaw ecosystem](#openclaw-ecosystem) · [Agent skills, plugins & MCP](#agent-skills-plugins--mcp) · [Agent infrastructure & testing](#agent-infrastructure--testing) · [Workflow automation](#workflow-automation) · [Browser & web agents](#browser--web-agents)

### Agent frameworks

- [Agent Development Kit (ADK)](https://google.github.io/adk-docs/) - Google's open-source framework for building, evaluating and deploying agents in Python, Java, Go and TypeScript. `open source`
- [Agent Zero](https://github.com/agent0ai/agent-zero) - Open-source agent framework that runs in a Docker container with a Linux environment, memory, tools and multi-agent cooperation. `open source` `self-hosted`
- [AutoGen](https://github.com/microsoft/autogen) - Microsoft's earlier multi-agent conversation framework, now in maintenance mode with Microsoft Agent Framework as its successor. `open source`
- [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview) - Python and TypeScript SDK exposing the agent loop, tools and context management that power Claude Code.
- [CrewAI](https://www.crewai.com) - Python framework for orchestrating role-based teams of agents that collaborate on tasks. `open source`
- [LangChain](https://www.langchain.com) - Framework for building LLM applications and agents with a large set of model and tool integrations. `open source`
- [LangGraph](https://www.langchain.com/langgraph) - Library for building stateful, graph-based agent workflows with cycles, persistence and human-in-the-loop steps. `open source`
- [Mastra](https://mastra.ai) - TypeScript framework for building agents and workflows with typed tools, memory and evaluations. `open source`
- [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) - Open-source SDK for building agents and multi-agent workflows in Python and .NET, succeeding AutoGen and Semantic Kernel. `open source`
- [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) - Open-source SDK for building agents with tools, handoffs, guardrails and tracing in Python and TypeScript. `open source`
- [OpenManus](https://github.com/FoundationAgents/OpenManus) - Open-source framework for building general-purpose agents with browser, shell, code-execution and web-search tools. `open source`
- [Pydantic AI](https://ai.pydantic.dev) - Type-safe Python agent framework from the Pydantic team with structured outputs and support for many model providers. `open source`
- [smolagents](https://github.com/huggingface/smolagents) - Small open-source Python library for agents that write and execute code to call tools. `open source`

### Personal & general-purpose agents

- [AgenticSeek](https://github.com/Fosowl/agenticSeek) - Local agent that browses the web, writes and runs code, and plans tasks using models on your own hardware. `open source` `self-hosted`
- [ai-manus](https://github.com/Simpleyyt/ai-manus) - Self-hostable general-purpose agent that runs terminal, browser, file and search tools inside Docker sandboxes. `open source` `self-hosted`
- [Claude Cowork](https://claude.com/product/cowork) - Anthropic's desktop agent that works across local files, connected apps and the browser to complete multi-step tasks.
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) - Self-hosted agent from Nous Research with persistent memory, reusable learned skills and gateways for messaging platforms. `open source` `self-hosted`
- [Incredible](https://www.incredible.one) - Desktop agent for Mac and Windows that works across the browser, local files and connected apps, pausing for approval before sensitive actions.
- [Kortix](https://github.com/kortix-ai/suna) - Open-source platform for running AI agents with skills, memory and connectors, each session in an isolated Linux environment; self-hosted or managed. `open source` `self-hosted`
- [Manus](https://manus.im) - Cloud agent that carries out multi-step tasks in a sandbox with a browser, shell and file system.
- [OpenFang](https://github.com/RightNow-AI/openfang) - Agent operating system written in Rust that ships as a single binary and runs scheduled autonomous agents. `open source` `self-hosted`
- [Orkas](https://orkas.ai) - Desktop workspace where a coordinating agent plans work and dispatches specialist agents, storing data and API keys on the user's machine. `open source`
- [Perplexity Computer](https://www.perplexity.ai/hub/blog/introducing-perplexity-computer) - Cloud agent from Perplexity that splits a goal into subtasks and routes them to different AI models.
- [Rakazo](https://github.com/elie222/rakazo) - Self-hostable platform for persistent bots, each with its own memory, scheduled routines, connected apps and sandboxed computer. `open source` `self-hosted`
- [Sistava](https://sistava.com) - Platform for deploying multiple business agents reachable through chat, email, voice and API channels.
- [Skales](https://skales.app) - Local-first desktop AI agent that runs recurring tasks, browser and desktop automation and multi-agent teams with cloud or local models. `self-hosted`
- [SwarmClaw](https://github.com/swarmclawai/swarmclaw) - Self-hosted multi-agent runtime with MCP client and server, persistent memory, schedules and chat-platform connectors. `open source` `self-hosted`

### OpenClaw ecosystem

- [clawdbot-formal-models](https://github.com/vignesh07/clawdbot-formal-models) - TLA+ models of OpenClaw's security properties, written when the project was still called Clawdbot. `open source`
- [ClawHub](https://github.com/openclaw/clawhub) - Public registry for publishing, versioning and installing OpenClaw skills and plugins. `open source`
- [Kimi Claw](https://www.kimi.com/bot) - Hosted OpenClaw service from Moonshot AI that deploys a persistent personal agent inside Kimi.
- [Lobster](https://github.com/openclaw/lobster) - Workflow engine for OpenClaw with typed JSON pipelines, jobs and approval gates. `open source`
- [lucinate](https://github.com/lucinate-ai/lucinate) - Terminal chat client written in Go for talking to agents over OpenClaw gateways, Hermes profiles and OpenAI-compatible endpoints. `open source`
- [Moltworker](https://github.com/cloudflare/moltworker) - Cloudflare's proof of concept for running OpenClaw in a Workers sandbox container instead of on local hardware. `open source`
- [nix-openclaw](https://github.com/openclaw/nix-openclaw) - Nix packaging for installing and configuring OpenClaw declaratively. `open source`
- [NVIDIA NemoClaw](https://github.com/NVIDIA/NemoClaw) - NVIDIA's open-source reference stack for running OpenClaw assistants inside the OpenShell sandbox with Nemotron models. `open source` `self-hosted`
- [OpenClaw](https://openclaw.ai) - Open-source personal AI agent that runs on your own machine and connects chat apps to tools; formerly Clawdbot and Moltbot. `open source` `self-hosted`
- [OpenClaw security guide](https://docs.openclaw.ai/security) - Official OpenClaw documentation on hardening and securing an installation.
- [openclaw-ansible](https://github.com/openclaw/openclaw-ansible) - Ansible playbook for automated, hardened OpenClaw installations on a server. `open source`
- [ZeroClaw](https://github.com/zeroclaw-labs/zeroclaw) - Rust-based single-binary agent runtime positioned as a lightweight alternative to OpenClaw, with a migration path from it. `open source` `self-hosted`

### Agent skills, plugins & MCP

Skills, plugins and MCP servers run with your agent's permissions. Review the source of any third-party extension before installing it.

- [AGENTS.md](https://agents.md) - Open convention for a repository file that gives coding agents project-specific instructions. `open source`
- [API.market MCP Gateway](https://api.market/mcp) - Hosted MCP gateway that lets AI agents discover, subscribe to and call APIs from the API.market catalog.
- [BGPT MCP](https://github.com/connerlambden/bgpt-mcp) - MCP server that lets AI assistants search scientific papers and retrieve structured experimental data from full texts.
- [claude-plugins-official](https://github.com/anthropics/claude-plugins-official) - Anthropic-maintained directory of plugins for Claude Code, including commands, agents, skills and MCP servers.
- [Hexis](https://github.com/Bevel-Software/Hexis) - Git-backed platform for managing and sharing skills, tools and context across AI agents through a remote MCP server. `open source` `self-hosted`
- [II-Commons Skills](https://github.com/Intelligent-Internet/II-Commons-Skills) - Agent skill and CLI for retrieving recent arXiv, PubMed and US policy documents with explicit date cutoffs. `open source`
- [MCP Registry](https://registry.modelcontextprotocol.io) - Official community-run registry for discovering publicly available MCP servers. `open source`
- [Metorial](https://metorial.com) - Open-source integration platform that connects AI agents to third-party tools through hosted MCP servers with OAuth and monitoring. `open source`
- [Model Context Protocol (MCP)](https://modelcontextprotocol.io) - Open protocol that standardizes how AI applications connect to external tools, data sources and prompts. `open source`
- [Not Human Search](https://nothumansearch.ai) - Search engine that indexes MCP servers and agent-readable sites, queryable through MCP, a REST API or the browser.
- [NotFair](https://github.com/nowork-studio/NotFair) - Open-source Claude Code skills for SEO, generative-engine optimization, Google Ads and Meta Ads, connected to live data through MCP servers. `open source`
- [Product Manager Skills](https://github.com/Digidai/product-manager-skills) - Community skill pack with product-management workflows for AI agents. `open source`
- [prompt-to-asset](https://github.com/MohamedAbdallah-14/prompt-to-asset) - MCP server that routes image generation requests from coding agents to multiple image models.
- [Roundtable](https://github.com/askbudi/roundtable) - MCP server that lets one coding assistant delegate tasks to others such as Claude Code, Cursor and Codex. `open source`
- [Superpowers](https://github.com/obra/superpowers) - Skills library for coding agents that adds structured workflows for planning, test-driven development and debugging. `open source`
- [Vox Director](https://github.com/Alisa0808/vox-director) - Agent skill that turns a topic into a paper-collage explainer video with script, artwork, motion, voice-over and captions; needs an Atlas Cloud API key. `open source`

### Agent infrastructure & testing

- [AgentBox](https://github.com/madarco/agentbox) - Runs Claude Code, Codex and other coding agents in parallel inside isolated local or cloud sandboxes. `open source`
- [Buddy](https://buddy.works) - CI/CD platform with cloud sandboxes for coding agents and an MCP server for running pipelines, deployments and reading build logs.
- [Composio](https://composio.dev) - Integration layer that gives agents authenticated access to hundreds of third-party apps through managed tools and MCP.
- [E2B](https://e2b.dev) - Cloud sandboxes for safely running code generated by AI agents, with open-source SDKs and infrastructure. `open source`
- [Hlido](https://hlido.eu) - Review site that scores AI agents against their claims and exposes the results through an MCP server.
- [Inferable](https://github.com/inferablehq/inferable) - Managed runtime for running distributed AI agents with tool calls executed on your own infrastructure. `open source`
- [OrcaReplay](https://github.com/Continuum-AI-Corp/OrcaReplay) - Local proxy that records a coding-agent session and replays it offline or forks it onto another model from a checkpoint. `open source` `self-hosted`
- [Screenpipe](https://github.com/screenpipe/screenpipe) - Source-available desktop app that records and indexes screen and audio locally, then exposes selected context to AI assistants and agent workflows through MCP. `self-hosted`
- [skill-optimizer](https://github.com/fastxyz/skill-optimizer) - CLI that benchmarks SKILL.md guidance against several models and iteratively rewrites it to improve tool-call accuracy. `open source`
- [WritBase](https://github.com/Writbase/writbase) - Task management system built for AI agents to create, track and complete work items.

### Workflow automation

- [Dify](https://dify.ai) - Self-hostable platform for building LLM apps and agent workflows visually, with RAG pipelines, model management and observability. `self-hosted`
- [Evaligo](https://www.evaligo.com) - Visual no-code builder for multi-step AI workflows with prompt testing across models and deployment as APIs or embeddable apps.
- [Heym](https://github.com/heymrun/heym) - Source-available, self-hosted visual platform for multi-agent workflows with RAG, MCP tools, human approvals, evals and tracing. `self-hosted`
- [Langflow](https://www.langflow.org) - Open-source visual builder for agent and RAG workflows that can be exported as APIs or MCP servers. `open source` `self-hosted`
- [MindPal](https://mindpal.space) - No-code platform for building AI agents and multi-agent workflows for business tasks.
- [n8n](https://n8n.io) - Source-available workflow automation platform with a visual editor, code steps and AI agent nodes that can be self-hosted. `self-hosted`
- [Zapier](https://zapier.com) - Automation platform connecting thousands of apps, with AI steps, agents and chatbots available inside workflows.

### Browser & web agents

- [Browser Use](https://github.com/browser-use/browser-use) - Open-source Python library that lets LLM agents control a web browser to navigate pages and complete tasks. `open source`
- [Browserbase (Stagehand)](https://www.browserbase.com) - Hosted headless-browser infrastructure for agents, plus Stagehand, an open-source framework for scripted and agentic browser automation.
- [Comet](https://www.perplexity.ai/comet) - Perplexity's web browser with a built-in assistant that can summarize pages and carry out tasks across tabs.
- [Steel Browser](https://github.com/steel-dev/steel-browser) - Open-source browser API for AI agents, with session management, proxies, screenshots and PDF capture. `open source` `self-hosted`

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Open-Source & Local AI

<img src="assets/icons/local-oss.svg" width="28" height="28" align="absmiddle" alt=""> *Run models on your own hardware, plus notable open-weight model families.*

**In this section:** [Run models locally](#run-models-locally) · [Open-weight models](#open-weight-models) · [Interfaces & creative toolkits](#interfaces--creative-toolkits)

### Run models locally

- [GPT4All](https://gpt4all.io) - Desktop app from Nomic for chatting with open-weight models on consumer hardware, including over local documents. `open source` `self-hosted`
- [Jan](https://jan.ai) - Open-source desktop app for running LLMs offline, with a local API server and optional cloud model connections. `open source` `self-hosted`
- [KoboldCpp](https://github.com/LostRuins/koboldcpp) - Single-file local LLM runner based on llama.cpp with a built-in interface aimed at story writing and role-play. `open source` `self-hosted`
- [llama.cpp](https://github.com/ggml-org/llama.cpp) - C/C++ inference engine for running quantized LLMs efficiently on CPUs and GPUs, and the basis of many local AI apps. `open source` `self-hosted`
- [LM Studio](https://lmstudio.ai) - Desktop application for discovering, running and serving open-weight models locally with a chat interface and local API server. `self-hosted`
- [MLX](https://github.com/ml-explore/mlx) - Apple's open-source array framework for running and fine-tuning models efficiently on Apple silicon. `open source`
- [Off Grid AI Desktop](https://getoffgridai.co/desktop) - Open-source desktop app that runs LLM chat, image generation, Whisper dictation and personal-memory RAG fully on-device. `open source` `self-hosted`
- [Ollama](https://ollama.com) - Open-source tool for downloading and running open-weight models locally through a simple CLI and API. `open source` `self-hosted`
- [TextGen (formerly text-generation-webui)](https://github.com/oobabooga/textgen) - Open-source local interface for running and chatting with LLMs across several backends, with extensions and an API. `open source` `self-hosted`
- [Unsloth](https://unsloth.ai) - Open-source library and local studio for memory-efficient fine-tuning and quantization of open-weight models. `open source`
- [vLLM](https://github.com/vllm-project/vllm) - Open-source high-throughput inference and serving engine for LLMs with an OpenAI-compatible API. `open source` `self-hosted`

### Open-weight models

- [CAJAL / PaperClaw](https://github.com/Agnuxo1/CAJAL) - Open-weight 4B and 9B models tuned for drafting scientific papers locally, distributed in GGUF format for Ollama. `open source` `self-hosted`
- [Flan-T5](https://github.com/google-research/t5x) - Google's instruction-tuned T5 models, still used as compact baselines for text-to-text tasks. `open source`
- [Gemma](https://gemma.ai) - Family of open-weight models from Google designed to run on laptops, phones and single GPUs. `open source` `self-hosted`
- [gpt-oss](https://openai.com/index/introducing-gpt-oss/) - Open-weight reasoning models from OpenAI released under Apache 2.0 for local and self-hosted use. `open source` `self-hosted`
- [Llama Models (Meta)](https://github.com/meta-llama/llama-models) - Meta's official repository of Llama model cards, licenses and utilities for downloading and running the weights.
- [NVIDIA Nemotron](https://www.nvidia.com/en-us/ai-data-science/foundation-models/nemotron/) - NVIDIA's family of open models for agentic reasoning, retrieval, document parsing and speech. `self-hosted`
- [Phi](https://azure.microsoft.com/en-us/products/phi) - Microsoft's family of small open-weight language models for on-device and low-cost inference. `open source` `self-hosted`
- [Qwen open-weight models](https://github.com/QwenLM) - Open-weight language, coding, vision and speech models from Alibaba's Qwen team. `open source` `self-hosted`
- [Vicuna](https://lmsys.org/blog/2023-03-30-vicuna/) - LMSYS chat model fine-tuned from Llama on shared conversations, an early open alternative to hosted assistants.

### Interfaces & creative toolkits

- [AnythingLLM](https://anythingllm.com) - Open-source desktop and server app for chatting with documents using local or hosted models, with agents and workspaces. `open source` `self-hosted`
- [ComfyUI](https://www.comfy.org) - Open-source node-based interface for building image, video and audio generation workflows with diffusion models. `open source` `self-hosted`
- [Deforum Stable Diffusion](https://github.com/deforum-art/deforum-stable-diffusion) - Open-source notebooks and scripts for generating keyframed animations with Stable Diffusion. `open source` `self-hosted`
- [InvokeAI](https://github.com/invoke-ai/InvokeAI) - Open-source creative engine for image generation with a canvas-based interface, node workflows and model management. `open source` `self-hosted`
- [LibreChat](https://www.librechat.ai) - Open-source, self-hosted chat interface that unifies many model providers with agents, MCP tools and multi-user support. `open source` `self-hosted`
- [Open WebUI](https://openwebui.com) - Self-hosted web chat interface for Ollama and OpenAI-compatible APIs with RAG, tools and multi-user management. `self-hosted`
- [Stable Diffusion web UI (AUTOMATIC1111)](https://github.com/AUTOMATIC1111/stable-diffusion-webui) - Browser interface for running Stable Diffusion locally, with text-to-image, image-to-image, inpainting and an extension ecosystem. `open source` `self-hosted`

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Image Generation & Editing

<img src="assets/icons/image.svg" width="28" height="28" align="absmiddle" alt=""> *Text-to-image models, photo editors and prompting references.*

**In this section:** [Image generators](#image-generators) · [Photo editing & enhancement](#photo-editing--enhancement) · [Avatars, headshots & portraits](#avatars-headshots--portraits) · [Prompting resources](#prompting-resources) · [Specialized image tools](#specialized-image-tools)

### Image generators

- [Adobe Firefly](https://firefly.adobe.com) - Adobe's generative image, video and audio app, also built into Photoshop and other Creative Cloud tools.
- [Artbreeder](https://artbreeder.com) - Creates and remixes portraits, characters and landscapes by blending images and adjusting visual traits collaboratively.
- [Bing Image Creator](https://www.bing.com/images/create) - Microsoft's image generator in Bing and Copilot, offering a choice of Microsoft and OpenAI image models.
- [Civitai](https://civitai.com) - Community hub for sharing and downloading open image and video model checkpoints, LoRAs and example prompts, with on-site generation.
- [Deep Dream Generator](https://deepdreamgenerator.com) - Online generator and community for creating images with text-to-image models and the original DeepDream style effects.
- [DeepAI](https://deepai.org) - Provides browser-based image generation, editing and chat tools along with simple APIs for developers.
- [FLUX](https://bfl.ai) - Image generation and editing model family from Black Forest Labs, with hosted API models and open-weight variants.
- [GPT Image](https://developers.openai.com/api/docs/models) - OpenAI image generation and editing models available in ChatGPT and through the API.
- [Grok Imagine](https://docs.grok.com/docs/models) - SpaceXAI's image and video generation models, available in Grok and through the Grok API.
- [Hotpot.ai](https://hotpot.ai) - Collection of tools for art generation, photo restoration, background removal and marketing graphics.
- [Ideogram](https://ideogram.ai) - Image generator known for rendering legible text and typography inside generated images.
- [Illustro](https://illustro.app) - Generates and edits illustrations in flat, line-art, storybook and 3D styles, with SVG recoloring and animation tools.
- [Krea](https://www.krea.ai) - Creative suite for real-time image generation, upscaling and video using its own and third-party models.
- [Leonardo.Ai](https://leonardo.ai) - Image and video generation platform with model selection, style controls and an API, owned by Canva.
- [Magnific (formerly Freepik)](https://www.magnific.com) - Creative platform combining a stock library with image, video and upscaling tools from many AI models.
- [Midjourney](https://midjourney.com) - Generates stylized, detailed images from text prompts through a web app and Discord.
- [Nano Banana (Gemini image models)](https://gemini.google/overview/image-generation/) - Google's image generation and editing models, available in the Gemini app and Gemini API.
- [NeuralBlender](https://neuralblender.com) - Generates images from text prompts in the browser.
- [NightCafe](https://creator.nightcafe.studio) - Generates art with a choice of image models and hosts community challenges and galleries.
- [Pixray](https://github.com/pixray/pixray) - Open-source text-to-image system from the VQGAN+CLIP era that runs from the command line, Python or Docker. `open source` `self-hosted`
- [Playform](https://playform.io) - AI art studio from Artrendex that lets artists train and use generative models on their own images without coding.
- [Raphael AI](https://raphael.app) - Browser-based text-to-image generator with editing tools such as upscaling, background removal and style transfer.
- [Recraft](https://www.recraft.ai) - Design-oriented image generator that produces raster and editable vector (SVG) graphics with consistent styles.
- [Seedream](https://seed.bytedance.com/en/seedream5_5) - ByteDance's model line for generating and editing images from text prompts.
- [Stable Diffusion (Stability AI)](https://stability.ai) - Open-weight text-to-image model family from Stability AI that can run locally or through hosted services.
- [WOMBO Dream](https://www.wombo.art) - Mobile and web app that turns text prompts into artwork in selectable styles.

### Photo editing & enhancement

- [AI Gahaku](https://ai-art.tokyo/en) - Turns portrait photos into paintings in the styles of classical and modern masters.
- [AirBrush](https://airbrush.com) - Portrait retouching app for mobile and desktop with skin smoothing, reshaping and background tools.
- [BeFunky](https://www.befunky.com) - Online photo editor, collage maker and graphic design tool with automatic enhancement and background removal.
- [Bigjpg](https://bigjpg.com) - Online upscaler that enlarges images, particularly anime-style artwork and illustrations, using neural networks.
- [Claid.ai](https://claid.ai) - Product-photo enhancement, background generation and upscaling for e-commerce, available as an app and an API.
- [Clipdrop](https://clipdrop.co) - Set of image tools for background removal, relighting, upscaling, cleanup and generation, owned by Jasper.
- [Deep Angel](https://deepangel.media.mit.edu) - MIT Media Lab art and research project that detects and erases objects from photos to illustrate media manipulation.
- [Deep Art Effects](https://www.deeparteffects.com) - Applies artistic style-transfer filters to photos, available as mobile and desktop apps.
- [Deep Image](https://deep-image.ai) - Online and API service for upscaling, denoising and enhancing photos in bulk.
- [FaceApp](https://www.faceapp.com) - Mobile app for editing portraits with face filters, retouching and age or hairstyle changes.
- [Fotor AI Photo Editor](https://www.fotor.com) - Online photo editor and design tool with one-tap enhancement, background removal and image generation.
- [Igly](https://igly.ai) - Image editor for background removal and replacement, upscaling, restoration, inpainting and product photos.
- [ImageUpscaler](https://imageupscaler.com) - Online toolkit for upscaling, deblurring and retouching images.
- [Lensa](https://prisma-ai.com/lensa) - Mobile photo editor from Prisma Labs for portrait retouching, background replacement and generated avatars.
- [Let's Enhance](https://letsenhance.io) - Online image upscaler that increases resolution and fixes compression artifacts for print and product photos.
- [Meitu](https://www.meitu.com) - Photo and video editing app known for portrait beautification, filters and generative effects.
- [Neural Love](https://neural.love) - Online tools for image generation and for enhancing and restoring photos and video.
- [Palette.fm](https://palette.fm) - Colorizes black-and-white photographs, with color styles that can be steered by text prompts.
- [PhotoAI](https://photoai.app) - Web app offering assorted automated photo editing tasks.
- [PhotoDirector](https://www.cyberlink.com/products/photodirector-photo-editing-software-365/overview_en_US.html) - CyberLink photo editor with layer editing, object removal, sky replacement and generative style effects.
- [Photoleap by Lightricks](https://www.lightricks.com/photoleap) - Lightricks mobile photo editor with generative image tools, background replacement and effects.
- [PhotoRefiner](https://photorefiner.com) - Web tool for automatic photo quality enhancement.
- [PhotoRestore.ai](https://photorestore.ai) - Restores old or damaged photos by repairing scratches and fading and colorizing black-and-white images.
- [Photoroom](https://www.photoroom.com) - Photo editor for product images that removes backgrounds and generates new scenes for sellers and marketers.
- [Picsart](https://picsart.com) - Photo and video editor with collage, drawing and generative tools for social content.
- [Pixlr](https://pixlr.com) - Browser-based photo editor and design suite with generative fill, background removal and image generation.
- [Prisma](https://prisma-ai.com) - Turns photos into artworks using AI filters.
- [Remini](https://www.remini.ai) - Mobile and web app that restores and sharpens old, blurry or low-resolution photos and videos.
- [Remove.bg](https://www.remove.bg) - Removes image backgrounds automatically, with an API and plugins for design tools.
- [Snapseed](https://play.google.com/store/apps/details?id=com.niksoftware.snapseed) - Google's mobile photo editor with selective adjustments, healing and filter tools.
- [Topaz Labs](https://www.topazlabs.com) - Desktop and cloud software for upscaling, denoising and sharpening photos and video.
- [TouchRetouch](https://www.adva-soft.com/touchretouch/) - Mobile app for removing unwanted objects, lines and blemishes from photos.
- [VSCO](https://www.vsco.co) - Photography app and community with film-style presets and editing tools for photos and video.
- [Waifu2x](https://waifu2x.udp.jp) - Online demo of the waifu2x upscaler for enlarging and denoising anime-style art and photos.
- [YouCam Makeup](https://www.perfectcorp.com/consumer/apps/ymk) - Virtual makeup and selfie retouching app with real-time try-on of beauty looks.

### Avatars, headshots & portraits

- [Generated Photos](https://generated.photos) - Library and generator of synthetic human faces and full-body images for design, testing and research.
- [MyPicNow](https://www.mypicnow.com) - Generates professional-style headshots from a user's own photos.

### Prompting resources

- [AI Art ES](https://aiartes.com/reference) - Reference pages of AI art styles and example outputs for prompt writing.
- [AI Teapot](https://rexwang8.github.io/resource/ai/teapot) - Personal reference page of AI image-generation resources.
- [BLIP](https://github.com/salesforce/BLIP) - Salesforce image-captioning and visual question answering model, often used to turn images into prompt text. `open source`
- [CLIP Interrogator](https://github.com/pharmapsychotic/clip-interrogator) - Generates a text prompt describing an image by combining CLIP and BLIP, for reuse in image generators. `open source`
- [Clip Retrieval](https://github.com/rom1504/clip-retrieval) - Toolkit for building CLIP embedding indexes and searching large image-text datasets by text or image. `open source`
- [The DALL·E 2 Prompt Book](https://pitch.com/v/DALL-E-prompt-book-v1-tmd33y) - Illustrated guide by Guy Parsons to style, lighting and composition terms for image prompts.
- [Generrated](https://generrated.com) - Visual grid comparing how DALL-E 2 renders different prompt styles and modifiers.
- [Midjourney Sref](https://sref-midjourney.com) - Collection of Midjourney style-reference (sref) codes with previews.
- [MidJourney Styles and Keywords Reference](https://github.com/willwulfken/MidJourney-Styles-and-Keywords) - GitHub reference of Midjourney styles, keywords and parameters with comparison images.
- [Midjourney Tips on Reddit](https://www.reddit.com/r/midjourney/comments/x5f3f4) - Reddit post with additional Midjourney tips.
- [Midlibrary](https://midlibrary.io) - Catalog of Midjourney styles and style-reference codes with sample images and guides.
- [Noonshot for Midjourney](https://app.noonshot.com/midjourney) - Form-based builder for assembling Midjourney prompts from styles, lighting and parameters.
- [Pro Prompting Tips on Reddit](https://www.reddit.com/r/midjourney/comments/vc9qhx/pro_prompting_tips/) - Reddit thread collecting Midjourney prompting tips from the community.
- [WikiArt: Paintings by Style](https://www.wikiart.org/en/paintings-by-style) - Visual encyclopedia of art movements and styles, useful for naming styles in image prompts.

### Specialized image tools

- [Breeze.ai](https://breeze.ai) - Generates product photos and ad creatives for e-commerce brands and marketers.
- [Deep Nostalgia](https://www.myheritage.com/deep-nostalgia) - MyHeritage feature that animates faces in old family photos.
- [FontVibe](https://fontvibe.ai) - Text effect generator that renders styled lettering as high-resolution PNG images with optional transparent backgrounds.
- [GANPaint Studio](https://ganpaint.io) - MIT-IBM research demo for adding or removing objects such as trees and doors in photos by editing GAN neurons.
- [Pixel Snapper](https://www.spritefusion.com/pixel-snapper) - Snaps AI-generated pixel art to a clean pixel grid and a fixed color palette, in the browser or with a Rust CLI. `open source`
- [Punch Needle Generator](https://www.punchneedle.co.il/en) - Generates punch needle embroidery patterns with color-coded yarn maps from text prompts or uploaded images.
- [Scribble Diffusion](https://scribblediffusion.com) - Open-source demo from Replicate that turns a rough sketch and a text prompt into a finished image. `open source`
- [This Person Does Not Exist](https://thispersondoesnotexist.com) - Displays a new photorealistic face of a non-existent person on each page load, generated with StyleGAN.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Video Generation & Editing

<img src="assets/icons/video.svg" width="28" height="28" align="absmiddle" alt=""> *Generative video models, avatar presenters and AI-assisted editors.*

**In this section:** [Video generators](#video-generators) · [Avatars & presenters](#avatars--presenters) · [Editing & repurposing](#editing--repurposing) · [Video utilities](#video-utilities)

### Video generators

Most of these models can also be used through an API on hosts such as fal and Replicate, listed under [Inference platforms & model hubs](#inference-platforms--model-hubs). To compare them, see the video leaderboards under [Benchmarks & leaderboards](#benchmarks--leaderboards).

- [Animaker](https://www.animaker.com/ai-video-maker) - Browser-based animation and video maker with AI generation of scripts, voiceovers and animated scenes.
- [Artlist AI](https://artlist.io/ai) - Generates images, video, music and voiceovers in one workspace, with a studio for keeping characters and scenes consistent across shots.
- [Dreamina](https://dreamina.capcut.com) - ByteDance's creative app for generating video and images with its Seedance and Seedream models.
- [Fliki](https://fliki.ai) - Turns scripts, blog posts and slides into narrated videos using AI voices and stock or generated media.
- [Gemini Omni](https://gemini.google/overview/video-generation/) - Google's video generation and conversational video editing model, available in the Gemini app and Gemini API.
- [Google Flow (Veo)](https://labs.google/fx/tools/flow) - Google's filmmaking tool built on its Veo video models, with scene building, extension and editing controls.
- [Hailuo AI](https://hailuoai.video) - MiniMax's consumer video generator for text-to-video and image-to-video clips.
- [HeyVid](https://heyvid.ai) - Generates videos and images from prompts in one web app.
- [Higgsfield](https://higgsfield.ai) - Video creation platform that wraps many third-party video and image models with camera-motion and effects presets.
- [invideo AI](https://invideo.io) - Generates edited videos with script, footage, voiceover and subtitles from a text prompt, with a browser editor for changes.
- [Kling AI](https://klingai.com) - Kuaishou's text- and image-to-video generator with native audio and multi-shot generation.
- [LTX](https://ltx.io) - Lightricks' open-weight audio-video generation models and the LTX Studio web app built on them.
- [Luma Dream Machine](https://lumalabs.ai/dream-machine) - Luma AI's app for generating and modifying video and images with its Ray model family.
- [Magic Hour](https://magichour.ai) - Browser-based platform for text-to-video, image-to-video, lip sync, face swap and video editing.
- [MaxVideoAI](https://maxvideoai.com) - Hub for generating video through several third-party video models from one interface.
- [Pika](https://pika.art) - Video generation platform for creating and editing short clips and effects from text, images and existing video.
- [PixVerse](https://pixverse.ai) - Video generation app and model family for text- and image-to-video clips, with web, mobile and API access.
- [Runway](https://runwayml.com) - Generative video platform with text- and image-to-video models and editing tools for filmmakers and creators.
- [Seedance](https://seed.bytedance.com/en/models) - ByteDance's model line for generating video from text prompts and reference images.
- [ShortsKit.ai](https://shortskit.ai) - Generates short-form vertical videos for social platforms.
- [VideoGen](https://videogen.io) - Turns prompts, scripts and articles into edited videos with voiceover, subtitles and b-roll.
- [Vidu](https://www.vidu.com) - ShengShu's video generator for text-, image- and reference-to-video clips with native audio, with an API.
- [Wan](https://wan.video) - Alibaba's video generation model family; earlier versions were released as open weights.

### Avatars & presenters

- [D-ID](https://www.d-id.com) - Creates talking-avatar videos and interactive agents from a photo and a script or audio.
- [Elai](https://elai.io) - Generates training and explainer videos with AI avatars and voices from text; part of Panopto.
- [Hedra](https://www.hedra.com) - Generates expressive talking and singing character videos from an image and audio or text.
- [HeyGen](https://www.heygen.com) - Generates videos with AI avatars and voices, including translation and lip-sync of existing footage.
- [Synthesia](https://www.synthesia.io) - Creates presenter-led videos from scripts using AI avatars and voices in many languages, aimed at training and business communication.
- [Tagshop AI](https://tagshop.ai) - Generates UGC-style video ads and talking-avatar videos from a script or product link.
- [UGCFast](https://ugcfast.ai) - Generates user-generated-content-style video ads with AI actors in multiple languages.

### Editing & repurposing

- [CapCut](https://www.capcut.com) - Video editor for mobile, desktop and web with auto-captions, templates and built-in generative tools.
- [Captions](https://www.captions.ai) - Mobile and web video app for talking-head content with auto-captions, editing and generated presenters.
- [ClipSpeedAI](https://clipspeed.ai) - Finds highlight moments in long videos and exports them as short clips for streamers and creators.
- [DaVinci Resolve](https://www.blackmagicdesign.com/products/davinciresolve/) - Professional video editing, color grading and audio suite with machine-learning masking, transcription and upscaling.
- [Descript](https://www.descript.com) - Edits video and podcasts by editing the transcript, with transcription, filler-word removal and voice tools.
- [FlexClip](https://www.flexclip.com) - Online video maker with templates plus AI text-to-video, script, subtitle and voiceover tools.
- [Flixier](https://flixier.com) - Browser-based video editor with automatic subtitles, translation and enhancement tools.
- [Kapwing](https://www.kapwing.com) - Browser-based collaborative video editor with AI subtitles, translation, clipping and generation features.
- [Lumen5](https://lumen5.com) - Converts blog posts and other text into branded marketing videos with automated scene and media selection.
- [OpenShorts](https://www.openshorts.app) - Clip generator that cuts long videos into vertical shorts with moment detection, face tracking, subtitles and dubbing. `open source` `self-hosted`
- [OpusClip](https://www.opus.pro) - Cuts long videos into captioned short clips for social platforms.
- [Orkas VideoStudio](https://github.com/Orkas-AI/Orkas-VideoStudio) - Local-first CLI and MCP toolkit that lets coding agents compose, edit and generate videos from plan.json timelines. `open source` `self-hosted`
- [Pictory](https://pictory.ai) - Turns scripts, articles and long recordings into short captioned videos using stock footage and AI voiceover.
- [Promo.com](https://promo.com) - Online maker for marketing and social video ads using templates, stock footage and AI-assisted creation.
- [RendrFX](https://www.rendrfx.com) - Template-based online video maker for small businesses.
- [Repurpose.io](https://repurpose.io) - Automatically reformats and republishes videos, livestreams and podcasts across social platforms.
- [Riverside](https://riverside.com) - Remote recording studio for podcasts and video with transcription, text-based editing and automatic clip creation.
- [VEED](https://www.veed.io) - Online video editor with automatic subtitles, translation, avatars and screen recording.
- [Videobolt](https://www.videobolt.net) - Template-based online maker for intros, music visualizers and promo videos.
- [Vimeo Create](https://vimeo.com/create) - Vimeo's template-based video maker for social and marketing clips.
- [Wave.video](https://wave.video) - Video marketing platform combining an online editor, live streaming, hosting and AI text-to-video tools.
- [Wisecut](https://www.wisecutvideo.com) - Automatically cuts silences, adds subtitles and balances background music in talking-head videos.

### Video utilities

- [AVCLabs Video Enhancer AI](https://www.avclabs.com/video-enhancer-ai) - Desktop software that upscales, denoises and restores low-resolution video footage.
- [Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam) - Open-source tool for real-time face swapping on a webcam feed or video using a single reference image. `open source` `self-hosted`
- [TubePrompter](https://tubeprompter.com) - Converts existing online videos into text prompts for video and image generators.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Audio, Music & Voice

<img src="assets/icons/audio.svg" width="28" height="28" align="absmiddle" alt=""> *Music generation, speech synthesis, transcription and audio post-production.*

**In this section:** [Music generation](#music-generation) · [Voice & text-to-speech](#voice--text-to-speech) · [Transcription & dictation](#transcription--dictation) · [Audio editing & mastering](#audio-editing--mastering)

### Music generation

- [AceTagGen](https://acetaggen.com) - Prompt builder for Suno that assembles style tags for mood, genre, instruments and effects within the length limit.
- [AIVA](https://www.aiva.ai) - Composes instrumental music in many styles for soundtracks, games and videos, with editable output.
- [Amadeus Code](https://www.amadeuscode.com) - Songwriting assistant app that generates melody and chord ideas for composers.
- [Boomy](https://boomy.com) - Lets users create songs with generative models and release them to streaming platforms.
- [Boppy](https://boppy.me) - Generates full songs with lyrics from a text description in any genre.
- [Bronze](https://bronze.ai) - Audio format and toolset that lets artists release music as generative models that play differently on each listen.
- [Dadabots](https://dadabots.com) - Research duo that trains neural networks on raw audio and runs nonstop generative music livestreams.
- [Ecrett Music](https://ecrettmusic.com) - Generates royalty-free background music for videos by choosing scene, mood and genre.
- [Endel](https://endel.io) - Generates personalized soundscapes for focus, relaxation and sleep that adapt to time of day and activity.
- [Google Flow Music](https://flowmusic.app) - Google Labs music creation tool, formerly Riffusion and ProducerAI, that generates and edits songs through a chat-style interface.
- [Google Magenta](https://magenta.tensorflow.org) - Google research project releasing open-source music and audio models, tools and plugins, including Magenta RealTime. `open source`
- [HookGenius](https://hookgenius.app) - Generates lyrics, song structures and style prompts intended for use with Suno.
- [Loudly](https://loudly.com) - Music platform that generates customizable royalty-free tracks from text or parameters for creators and developers.
- [Lyria](https://deepmind.google/models/lyria/) - Google DeepMind's music generation models for creating tracks and clips from text prompts.
- [Mubert](https://mubert.com) - Generates royalty-free background music streams and tracks for creators, apps and brands.
- [NSynth Super](https://nsynthsuper.withgoogle.com) - Google's open-source hardware synthesizer experiment that blends instrument sounds using the NSynth neural network. `open source`
- [Soundful](https://www.soundful.com) - Generates royalty-free tracks from genre templates for creators and producers, with stem downloads.
- [Soundraw](https://soundraw.io) - Generates royalty-free music that creators can customize by mood, genre, length and instruments.
- [Stable Audio](https://stableaudio.com) - Stability AI's music and sound-effect generation models, with open-weight variants and a hosted app.
- [Suno](https://suno.com) - Generates complete songs with vocals, lyrics and instrumentation from text prompts.
- [Udio](https://www.udio.com) - Generates songs with vocals and instrumentation from text prompts and lets users extend and remix tracks.
- [WaveAI](https://www.wave-ai.net) - Maker of LyricStudio and MelodyStudio, songwriting assistants that suggest lyrics, melodies and chords.

### Voice & text-to-speech

- [Acapela Group](https://www.acapela-group.com) - Provides text-to-speech voices and personal voice banking for assistive, transport and embedded uses.
- [Balabolka](https://www.cross-plus-a.com/balabolka.htm) - Windows text-to-speech program that reads documents aloud and saves audio files using installed system voices.
- [Cartesia](https://cartesia.ai) - Low-latency text-to-speech and voice API for building real-time voice agents.
- [CereProc](https://www.cereproc.com) - Develops text-to-speech voices with regional accents and custom voice creation for products and accessibility.
- [ElevenLabs](https://elevenlabs.io) - Speech synthesis platform for text-to-speech, voice cloning, dubbing and conversational voice agents, with an API.
- [Hume AI](https://www.hume.ai) - Expressive speech models and a speech-to-speech voice interface for building emotionally responsive voice apps.
- [iSpeech](https://www.ispeech.org) - Text-to-speech and speech recognition APIs, SDKs and online tools for developers.
- [Lokutor](https://lokutor.com) - Voice AI platform combining speech-to-text, LLM and text-to-speech for building voice agents, with REST and WebSocket APIs.
- [LOVO AI](https://www.lovo.ai) - Voiceover generator with a large voice library, voice cloning and a built-in video editor called Genny.
- [Modulate](https://modulate.ai) - Voice intelligence company whose ToxMod product detects toxic behavior in game and platform voice chat for moderators.
- [Murf AI](https://murf.ai) - Text-to-speech studio with a library of voices for voiceovers, plus voice cloning, dubbing and an API.
- [NaturalReader](https://www.naturalreaders.com) - Text-to-speech reader for documents, web pages and ebooks, with apps and a browser extension.
- [ReadSpeaker](https://www.readspeaker.com) - Text-to-speech for websites, learning platforms and embedded devices, with custom voice development.
- [Resemble AI](https://www.resemble.ai) - Voice cloning and speech synthesis platform with real-time voice conversion and deepfake audio detection.
- [Speechify](https://www.speechify.com) - Reads documents, web pages and books aloud with natural-sounding voices across mobile, desktop and browser.
- [Voice Dream](https://www.voicedream.com) - Mobile and Mac reading app that speaks documents, ebooks and web articles aloud with adjustable voices.
- [WellSaid](https://wellsaidlabs.com) - Text-to-speech studio and API with licensed voice-actor voices for training, marketing and product audio.

### Transcription & dictation

- [AI Dictation](https://aidictation.com) - Voice-to-text app for macOS, Windows, iOS and Android with offline recognition on supported devices and optional cloud cleanup.
- [Cue](https://heycue.io) - Desktop voice app for macOS and Windows with push-to-talk dictation and meeting transcription, polishing text with a local model.
- [Deepgram](https://deepgram.com) - Speech-to-text, text-to-speech and voice-agent APIs for developers.
- [EKHOS AI](https://ekhos.ai) - Transcribes audio and video files and live recordings, with a built-in proofreading editor.
- [Nuance](https://www.nuance.com) - Microsoft-owned speech recognition company behind Dragon dictation and clinical documentation software.
- [OpenQuack](https://github.com/larryxiao/openquack) - On-device voice dictation app for macOS that transcribes speech and pastes the text at the cursor.
- [RambleFix](https://ramblefix.com) - Turns spoken voice notes into cleaned-up, structured written text and summaries.
- [Rev.ai](https://www.rev.ai) - Speech-to-text API for transcribing recorded and streaming audio, from the Rev transcription service.
- [Speak AI](https://speakai.co) - Transcribes audio and video, analyzes the transcripts and scores calls against custom rubrics.
- [Superwhisper](https://superwhisper.com) - Mac dictation app that transcribes speech with local or cloud models and custom modes.
- [Vocova](https://vocova.app) - Transcription service with speaker diarization, many supported languages and bilingual export.
- [VoiceIn](https://dictanote.co/voicein/) - Chrome extension for dictating text by voice into any web text field.
- [Whisper](https://github.com/openai/whisper) - Open-source speech recognition model for multilingual transcription and translation that runs locally. `open source` `self-hosted`
- [Wispr Flow](https://wisprflow.ai) - System-wide voice dictation app that cleans up speech into formatted text in any application.

### Audio editing & mastering

- [Adobe Podcast](https://podcast.adobe.com) - Browser tools for recording and cleaning up spoken audio, including Enhance Speech for removing background noise and echo.
- [AI Mastering](https://aimastering.com) - Automated online audio mastering service with an API and an open-source mastering algorithm.
- [LALAL.AI](https://www.lalal.ai) - Separates vocals, instruments and noise from audio and video files.
- [LANDR](https://www.landr.com) - Automated mastering service combined with distribution, plugins, samples and collaboration tools for musicians.
- [Moises](https://moises.ai) - Practice app for musicians that separates stems, detects chords and changes pitch or tempo.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Writing & Content

<img src="assets/icons/writing.svg" width="28" height="28" align="absmiddle" alt=""> *Writing assistants, marketing copy, translation and search visibility.*

**In this section:** [Writing assistants](#writing-assistants) · [Marketing & social content](#marketing--social-content) · [Translation & localization](#translation--localization) · [SEO & AI visibility](#seo--ai-visibility)

### Writing assistants

- [Free Tegami Tools JP](https://free-tegami-tools.jp) - Japanese-language AI writing tools for ceremonial and business correspondence such as speeches, greetings and letters.
- [Grammarly](https://www.grammarly.com) - Checks grammar, clarity and tone and offers rewriting suggestions across browsers, documents and email.
- [Jenni AI](https://jenni.ai) - Writing assistant for academic work with autocomplete, source-based citations and reference formatting.
- [LogicBalls](https://logicballs.com) - Collection of template-based AI writing tools for marketing, business and everyday content.
- [Phrasly](https://phrasly.ai) - Rewrites AI-generated text to read more naturally and includes an AI-content detector.
- [QuillBot](https://quillbot.com) - Paraphrasing, grammar checking and summarizing tools for students and writers.
- [Scribens](https://www.scribens.com) - Grammar and spelling checker for English and French with browser and office integrations.
- [TextCraft](https://github.com/suncloudsmoon/TextCraft) - Open-source Microsoft Word add-in that adds text generation, proofreading and rewriting inside the editor. `open source`
- [unslop](https://github.com/MohamedAbdallah-14/unslop) - Command-line tool that strips common AI writing patterns from text while leaving code blocks and URLs unchanged. `open source`

### Marketing & social content

- [Copy.ai](https://www.copy.ai) - Go-to-market workflow platform for sales and marketing content, now part of Fullcast.
- [Describely (by Copysmith)](https://describely.ai) - Generates and enriches e-commerce product descriptions, titles and metadata in bulk; successor to the Copysmith copywriting tool.
- [Jasper](https://www.jasper.ai) - Marketing-focused AI platform for generating and managing on-brand copy and campaign content.
- [Letterfork](https://letterfork.com) - Rewrites a newsletter into platform-specific social posts in the author's own writing voice.
- [SocialBu](https://socialbu.com) - Social media management platform for scheduling, publishing, monitoring and automating posts across major networks.
- [SocialStudio](https://www.socialstudio.ai) - Generates and schedules social media posts, images and flyers for businesses.
- [Typeface](https://typeface.ai) - Enterprise platform that generates and personalizes on-brand marketing text, images and video across campaigns and channels.

### Translation & localization

- [DeepL](https://www.deepl.com) - Machine translation service for text and documents, with a writing assistant and a developer API.
- [DeepTranslate](https://deeptranslate.ai) - Browser extension for bilingual web page translation, with tools for translating documents and video subtitles.
- [LocalePack](https://localepack.app) - Translates locale files for browser extensions, Next.js, i18next and vue-i18n while preserving placeholders and structure.
- [NitroTranslate](https://nitrotranslate.com) - Human translation service with an API that AI agents can order from and pay through the Machine Payments Protocol.
- [Reverso](https://www.reverso.net) - Translation tool that shows words and phrases in context, with a browser extension and language-learning features.

### SEO & AI visibility

- [AgentReady](https://agentready.site) - Scores a website's readiness for AI agents and crawlers, checking llms.txt, schema markup, bot access and related signals.
- [AI Visibility Monitor](https://github.com/WorkSmartAI-alt/ai-visibility-monitor) - Python toolkit that checks whether ChatGPT, Claude and Perplexity cite a given site, run locally with your own API keys. `open source` `self-hosted`
- [AuditZap](https://auditzap.io) - Audits a website for SEO, performance and site-health issues and generates code-level fix instructions.
- [GEOScore](https://geoscoreai.com) - Scans a website with technical checks for how well it can be read and cited by AI search engines.
- [Keyword Surfer](https://chromewebstore.google.com/detail/keyword-surfer/bafijghppfhdpldihckdcadbcobikaca) - Chrome extension from Surfer that shows search volume, related keywords and on-page data in Google results.
- [LLM Optimizer](https://llmopt.metavert.io) - Measures how ChatGPT, Claude, Gemini and Perplexity cite and recommend a brand, with scores and optimization suggestions.
- [Parse](https://parse.gl) - Tracks how a brand, its competitors and cited sources appear in ChatGPT and Google AI Overviews answers.
- [PromptEden](https://www.prompteden.com) - Monitors how AI assistants such as ChatGPT, Claude, Gemini and Perplexity describe a brand and which competitors they recommend.
- [RankingRider](https://www.rankingrider.com) - Bulk-optimizes Shopify product titles, descriptions and metadata for search using CSV import and export.
- [Serplux](https://serplux.com) - SEO platform with rank tracking, AI search visibility reports and task-specific AI agents for digital marketing.
- [Waldium](https://waldium.com) - Blog platform that generates and publishes posts structured to be cited by AI assistants, with citation tracking.
- [Writesonic](https://writesonic.com) - Content and SEO platform for drafting articles and tracking brand visibility in AI search results.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Productivity & Collaboration

<img src="assets/icons/productivity.svg" width="28" height="28" align="absmiddle" alt=""> *Meetings, notes, documents, presentations and everyday work tools.*

**In this section:** [Meetings & notes](#meetings--notes) · [Presentations & documents](#presentations--documents) · [Tasks & knowledge](#tasks--knowledge) · [Email & communication](#email--communication) · [Browser extensions](#browser-extensions) · [Everyday utilities](#everyday-utilities)

### Meetings & notes

- [Convo](https://www.itsconvo.com) - Meeting assistant that listens live, suggests responses during calls and automates follow-up tasks.
- [Fathom](https://fathom.video) - Meeting assistant that records, transcribes, highlights and summarizes calls.
- [Fireflies.ai](https://fireflies.ai) - Meeting assistant that joins calls to record, transcribe and summarize them, with searchable transcripts.
- [Granola](https://www.granola.ai) - Notepad that captures meeting audio on your device, without a bot joining, and expands your notes.
- [Krisp](https://krisp.ai) - Removes background noise on calls and adds meeting transcription and notes without a bot.
- [Otter.ai](https://otter.ai) - Meeting assistant that records, transcribes and summarizes conversations in real time.
- [tl;dv](https://tldv.io) - Records and transcribes meetings in many languages and produces summaries for sales and product teams.

### Presentations & documents

- [AnySlide](https://anyslide.app) - Generates slide decks as editable HTML slides or fully rendered images, with support for Chinese, Japanese and Korean text.
- [Beautiful.ai](https://www.beautiful.ai) - Presentation software that applies design rules automatically and generates slide drafts from prompts.
- [Gamma](https://gamma.app) - Generates presentations, documents and simple websites from a prompt or outline.
- [Instafill.ai](https://instafill.ai) - Tool that fills out PDF forms automatically from information you provide or upload.
- [Microsoft 365 Copilot](https://www.microsoft.com/en-us/microsoft-365-copilot) - Copilot for work accounts, grounded in an organization's Microsoft 365 content and built into Word, Excel, Outlook and Teams.
- [Plus AI](https://plusai.com) - Add-on that generates and edits presentations inside Google Slides and PowerPoint.

### Tasks & knowledge

- [MindMap AI](https://mindmapai.app) - Turns text, documents and research into structured mind maps for planning and organizing ideas.
- [monday.com](https://monday.com) - Work management platform for planning and tracking projects, with built-in AI features for automation and summaries.
- [Notion AI](https://www.notion.com/product/ai) - Assistant built into Notion for writing, summarizing, searching and answering questions across a workspace.
- [Remio](https://remio.ai) - Local-first knowledge base that indexes files, notes, web pages, recordings and messages for semantic search and AI answers.
- [Scribe](https://scribe.com) - Records on-screen workflows and turns them into step-by-step guides, SOPs and training documents.
- [Taskade](https://www.taskade.com) - Collaborative workspace for tasks, notes and mind maps with built-in AI agents and workflow automations.
- [Todoist](https://todoist.com) - Task manager with an optional AI assistant for breaking down, rewording and capturing tasks.
- [UnSoloMind](https://unsolomind.com) - Assistant that answers questions from your own knowledge base.

### Email & communication

- [Ano.chat](https://ano.chat) - Team chat app that runs Claude Code sessions inside channels and threads with shared context.
- [Superhuman Mail](https://superhuman.com) - Keyboard-driven email client with drafting, summarizing and triage assistance.

### Browser extensions

- [MemoryPlugin](https://www.memoryplugin.com) - Shares long-term memory across ChatGPT, Claude, Gemini and other AI tools through a browser extension and MCP server.

### Everyday utilities

- [CustomPod](https://custompod.io) - Creates a personalized daily audio briefing from updates on a user's chosen sites and apps.
- [Domain Generator](https://freedomaingenerator.com) - Suggests domain names from a description and checks availability and registrar prices.
- [Kitmul](https://kitmul.com) - Collection of browser-based utilities for PDFs, images, video, text and developer tasks.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Design & Creative Tools

<img src="assets/icons/design.svg" width="28" height="28" align="absmiddle" alt=""> *Design, branding, 3D and storytelling.*

**In this section:** [Design & branding](#design--branding) · [3D & games](#3d--games) · [Comics & storytelling](#comics--storytelling)

### Design & branding

- [Canva](https://www.canva.com) - Online design platform for graphics, presentations and video, with built-in image generation, photo editing and writing tools.
- [Figma Make](https://www.figma.com/make/) - Figma's prompt-to-prototype tool that turns descriptions and designs into working interactive apps.
- [Playground](https://playground.com) - Template-based graphic design tool with built-in image generation and instruction-based editing.
- [Woopicx](https://woopicx.com) - Searchable library of icons, illustrations and 3D assets with AI-assisted image search.

### 3D & games

- [Meshy](https://www.meshy.ai) - Generates textured 3D models from text or images for games, 3D printing and prototyping.
- [Rosebud AI](https://rosebud.ai) - Builds browser games and interactive 3D apps from natural-language prompts.
- [Scenario](https://www.scenario.com) - Generates style-consistent game art and production assets using custom-trained image models.
- [Spline](https://spline.design) - Browser-based 3D design tool for interactive web scenes, with text- and image-to-3D generation.
- [ThreeDee AI 3D Generator](https://www.threedee.design/products/ai-3d-generator/) - Generates downloadable 3D models from text prompts or a single image; a companion tool makes printable busts from portrait photos.
- [Tripo](https://www.tripo3d.ai) - Generates 3D models from text or images, with rigging and retopology tools.

### Comics & storytelling

- [Comicory](https://www.comicory.com) - Generates multi-panel comics from a story prompt while keeping characters consistent across panels.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Data, Analytics & Business

<img src="assets/icons/data-business.svg" width="28" height="28" align="absmiddle" alt=""> *Analytics, customer-facing automation, hiring and commerce.*

**In this section:** [Data & analytics](#data--analytics) · [Sales, marketing & support](#sales-marketing--support) · [Careers & hiring](#careers--hiring)

### Data & analytics

- [AI for Database](https://aifordatabase.com) - Lets you query a connected database in plain English and build dashboards and alerts from the results.
- [Better Analyst](https://betteranalyst.com) - AI data analyst that connects spreadsheets, databases and analytics sources, answers questions in plain English and builds dashboards and reports.
- [Deepnote](https://deepnote.com) - Collaborative data notebook with AI assistance for writing and explaining SQL and Python analyses.
- [Frank](https://www.hifrank.ai) - Runs AI-moderated voice interviews with a company's customers and summarizes the transcripts into themes.
- [Vizologi](https://vizologi.com) - Generates business model canvases and market analyses, alongside a library of company business models.

### Sales, marketing & support

- [Autotouch AI](https://www.autotouch.ai) - Sales engagement platform for B2B teams with account research agents, contact enrichment and multichannel outreach sequences.
- [Decagon](https://decagon.ai) - Customer support agents for enterprises across chat, email and voice.
- [Fin (Intercom)](https://fin.ai) - Customer service agent that resolves support queries across chat, email, messaging and voice.
- [Firework](https://firework.com) - Video commerce platform offering shoppable short video, livestream shopping and AI sales assistants for retail websites.
- [Lervos](https://lervos.com) - Drafts client proposals for freelancers from project details.
- [Overloop CLI](https://github.com/sortlist/overloop-cli) - Command-line client for the Overloop outbound sales platform, for sourcing contacts and running email and LinkedIn campaigns.
- [Regie.ai](https://www.regie.ai) - Sales engagement platform that uses AI agents to find prospects, write outreach and coordinate tasks with human sellers.
- [Sierra](https://sierra.ai) - Platform for building branded customer service agents for chat and voice.
- [Signals CLI](https://github.com/sortlist/signals-cli) - Command-line tool from Sortlist that monitors buying-intent signals such as LinkedIn engagement, job changes and funding events.
- [Soda](https://getsoda.app) - Knowledge layer for customer-facing teams that builds a shared memory from calls, apps and conversations.
- [Twig](https://www.twig.so) - AI support agent that answers customer tickets from a company's knowledge sources and assists human agents.

### Careers & hiring

- [AI Dev Jobs](https://aidevboard.com) - Job board for AI and ML engineering roles with a REST API and MCP server for agents.
- [Aural](https://github.com/1146345502/aural-oss) - Open-source, self-hostable AI interview platform for voice, chat and video interviews with adaptive follow-ups and automated reports. `open source` `self-hosted`
- [bugfree.ai](https://bugfree.ai) - Practice platform for system design and behavioral interviews with AI-generated feedback.
- [Interviews by AI](https://interviewsby.ai) - Mock interview practice that generates questions from a job description and gives feedback on your answers.
- [Resumemind](https://resumemind.com) - Resume builder and analyzer aimed at software engineers.
- [Rezi](https://www.rezi.ai) - Resume builder that drafts and tailors resumes to job descriptions and checks them for applicant-tracking compatibility.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Education & Learning

<img src="assets/icons/education.svg" width="28" height="28" align="absmiddle" alt=""> *Courses, reading, channels and study aids for learning AI and learning with AI.*

**In this section:** [Courses](#courses) · [Blogs & reading](#blogs--reading) · [YouTube channels](#youtube-channels) · [Books](#books) · [Interactive tools](#interactive-tools) · [Study & tutoring tools](#study--tutoring-tools) · [Student & educator offers](#student--educator-offers)

### Courses

- [Artificial Intelligence Nanodegree (Udacity)](https://www.udacity.com/course/ai-artificial-intelligence-nanodegree--nd898) - Udacity program on classical AI covering search, planning, adversarial game playing and probabilistic models.
- [Coursera](https://www.coursera.org) - Online course platform hosting university and industry programs, including widely used machine learning courses.
- [DeepLearning.AI](https://www.deeplearning.ai) - Andrew Ng's education company offering courses and specializations on machine learning, deep learning and generative AI.
- [fast.ai](https://course.fast.ai) - Practical deep learning courses and the fastai library, taught code-first for programmers.
- [Google AI Education](https://ai.google/education/) - Google's collection of learning resources and courses about AI.
- [Hugging Face Learn](https://huggingface.co/learn) - Hugging Face's courses on language models, agents, diffusion, audio and other machine learning topics.
- [Learn Agentic Patterns](https://learnagenticpatterns.com) - Interactive curriculum covering agentic AI design patterns with code examples and architecture diagrams.
- [Learning Python for Data Analysis and Visualization (Udemy)](https://www.udemy.com/course/learning-python-for-data-analysis-and-visualization/) - Jose Portilla — Udemy video course on data analysis and visualization with pandas and Matplotlib.
- [Machine Learning Scientist with Python (DataCamp)](https://www.datacamp.com/tracks/machine-learning-scientist-with-python) - DataCamp career track teaching supervised, unsupervised and deep learning methods in Python.
- [Machine Learning Specialization (Andrew Ng, Coursera)](https://www.coursera.org/specializations/machine-learning-introduction) - Andrew Ng's introductory course series on supervised learning, neural networks and recommender systems, taught in Python.
- [MicroMasters Program in Artificial Intelligence (ColumbiaX, edX)](https://www.edx.org/micromasters/artificial-intelligence) - Columbia University's graduate-level course series on AI, machine learning, robotics and animation.
- [MIT OpenCourseWare 6.034 Artificial Intelligence](https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/) - Patrick Winston's MIT lecture course on AI fundamentals, including search, constraints, learning and reasoning.

### Blogs & reading

- [Adapt or Die](https://adaptordie.io) - Independent editorial site covering agentic commerce and AI agents in e-commerce.
- [Analytics Vidhya](https://www.analyticsvidhya.com) - Community site with tutorials, articles, courses and hackathons on data science and machine learning.
- [Data Science Central](https://www.datasciencecentral.com) - Community publication with articles and discussions on data science, analytics and AI.
- [Distill](https://distill.pub) - Journal of interactive, visual explanations of machine learning research; on hiatus since 2021 with its archive online.
- [Google DeepMind Blog](https://deepmind.google/blog/) - Google DeepMind's posts on research results, model releases and real-world applications.
- [Google Research Blog](https://research.google/blog/) - Google Research's blog covering new papers, methods and applied AI work.
- [KDnuggets](https://www.kdnuggets.com) - Long-running site with news, tutorials and opinion pieces on data science, machine learning and AI.
- [Machine Learning Mastery](https://machinelearningmastery.com) - Tutorial site with step-by-step guides to machine learning and deep learning in Python.
- [Microsoft AI Blog](https://blogs.microsoft.com/ai/) - Microsoft's official stories and announcements about its AI research and products.
- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html) - Official scikit-learn guide explaining its machine learning algorithms with examples and usage advice. `open source`
- [Towards Data Science](https://towardsdatascience.com) - Independent publication of practitioner-written articles on data science, machine learning and AI.

### YouTube channels

- [3Blue1Brown](https://www.youtube.com/c/3blue1brown) - Animated explanations of mathematics, including a widely used series on neural networks and transformers.
- [AI Coffee Break with Letitia](https://www.youtube.com/c/AICoffeeBreak) - Short explainers of recent machine learning and NLP research papers.
- [AI Engineering](https://www.youtube.com/c/AIEngineeringLife) - Tutorials on data engineering, MLOps and applied machine learning.
- [The AI Epiphany](https://www.youtube.com/c/TheAIEpiphany) - Aleksa Gordić's paper walkthroughs and code deep-dives on machine learning research.
- [AI Sciences](https://www.youtube.com/c/AISciences) - AI and machine learning tutorials from a course publisher.
- [The AI University](https://www.youtube.com/c/TheAIUniversity) - Tutorials on AI, machine learning and data science topics.
- [AI4ALL Open Learning](https://www.youtube.com/c/AI4ALL) - Channel of the AI4ALL nonprofit, which runs AI education programs for underrepresented students.
- [Brandon Rohrer](https://www.youtube.com/c/BrandonRohrer) - Brandon Rohrer's plain-language explanations of how machine learning and neural network methods work.
- [CodeEmporium](https://www.youtube.com/c/CodeEmporium) - Explanations of machine learning concepts and architectures such as transformers, with code walkthroughs.
- [Corey Schafer](https://www.youtube.com/user/schafer5) - Python programming tutorials, including pandas and Matplotlib series used in data work.
- [Daniel Bourke](https://www.youtube.com/c/Mrdbourke) - Daniel Bourke's machine learning tutorials, long-form PyTorch and TensorFlow courses and learning advice.
- [Data Professor](https://www.youtube.com/c/DataProfessor) - Chanin Nantasenamat's tutorials on data science, bioinformatics and building data apps.
- [Data School](https://www.youtube.com/user/dataschool) - Kevin Markham's tutorials on pandas, scikit-learn and practical machine learning in Python.
- [deeplizard](https://www.youtube.com/c/deeplizard) - Structured video courses on deep learning, neural networks and reinforcement learning fundamentals.
- [Giant Neural Network](https://www.youtube.com/c/GiantNeuralNetwork) - Beginner-level animated series introducing how neural networks work.
- [Hadelin de Ponteves](https://www.youtube.com/c/HadelinDePonteves) - Channel of course instructor Hadelin de Ponteves with AI and machine learning material.
- [Henry AI Labs](https://www.youtube.com/c/HenryAILabs) - Connor Shorten's summaries of deep learning research papers and trends.
- [Kaggle (YouTube)](https://www.youtube.com/user/kaggledotcom) - Kaggle's channel with competition walkthroughs, interviews and data science tutorials.
- [Krish Naik](https://www.youtube.com/user/krishnaik06) - Krish Naik's tutorials on data science, machine learning, deep learning and generative AI.
- [Lex Fridman](https://www.youtube.com/user/lexfridman) - Long-form interview podcast whose guests include many AI researchers and engineers.
- [Luis Serrano](https://www.youtube.com/c/LuisSerrano) - Luis Serrano's visual, low-math explanations of machine learning and AI concepts.
- [Machine Learning Street Talk](https://www.youtube.com/c/MachineLearningStreetTalk) - Long-form technical interviews and debates with AI researchers.
- [Machine Learning TV](https://www.youtube.com/c/MachineLearningTV) - Channel posting machine learning lecture clips and tutorial videos.
- [MIT OpenCourseWare](https://www.youtube.com/user/MIT) - Recorded MIT lecture courses, including AI, machine learning and mathematics classes.
- [NVIDIA AI Podcast](https://www.youtube.com/playlist?list=PL5B692fm6--sgm4RUV7FHS1b6bhk9cf4j) - NVIDIA's interview podcast with researchers and practitioners applying AI across industries.
- [Paul G. Allen School](https://www.youtube.com/user/UWCSE) - University of Washington computer science talks, colloquia and lectures, including AI research seminars.
- [Python Engineer](https://www.youtube.com/c/PythonEngineer) - Patrick Loeber's Python tutorials covering PyTorch, machine learning from scratch and related tooling.
- [Python Programmer](https://www.youtube.com/c/PythonProgrammer) - Videos on learning Python and getting started in data science.
- [sentdex](https://www.youtube.com/user/sentdex) - Harrison Kinsley's Python tutorials on machine learning, neural networks from scratch and applied AI projects.
- [The Sound of AI](https://www.youtube.com/c/TheSoundofAI) - Valerio Velardo's tutorials on audio signal processing and deep learning for music and audio.
- [StatQuest with Josh Starmer](https://www.youtube.com/user/joshstarmer) - Josh Starmer's step-by-step explanations of statistics and machine learning concepts.
- [Two Minute Papers](https://www.youtube.com/user/keeroyz) - Short videos summarizing new research papers in AI, graphics and simulation.
- [Welch Labs](https://www.youtube.com/user/Taylorns34) - Visual explainers on mathematics and how neural networks and modern AI models work.
- [What's AI](https://www.youtube.com/c/WhatsAI) - Louis-François Bouchard's short explanations of new AI papers, models and concepts.
- [Yannic Kilcher](https://www.youtube.com/c/YannicKilcher) - Detailed walkthroughs of machine learning research papers plus ML news commentary.

### Books

- [Advanced Analytics with Spark](https://www.oreilly.com/library/view/advanced-analytics-with/9781491972946/) - Sandy Ryza, Uri Laserson, Sean Owen, Josh Wills — Patterns for large-scale data analysis and machine learning with Apache Spark.
- [Algorithms of Oppression](https://nyupress.org/9781479837243/algorithms-of-oppression/) - Safiya Umoja Noble — Examines how search engine algorithms can reinforce racial and gender bias.
- [Applied Predictive Modeling](https://www.appliedpredictivemodeling.com) - Max Kuhn, Kjell Johnson — Practical guide to the predictive modeling process, with examples in R.
- [Artificial Intelligence: A Modern Approach](https://aima.cs.berkeley.edu) - Stuart Russell, Peter Norvig — Standard university textbook surveying the whole field of artificial intelligence.
- [Bayesian Reasoning and Machine Learning](https://web4.cs.ucl.ac.uk/staff/D.Barber/publications/BRML.pdf) - David Barber — Textbook on graphical models and Bayesian methods for machine learning, distributed as a PDF by the author.
- [Big Data: Principles and Best Practices of Scalable Realtime Data Systems](https://www.manning.com/books/big-data) - Nathan Marz, James Warren — Explains the Lambda Architecture for building scalable batch and real-time data systems.
- [Building Intelligent Systems: A Guide to Machine Learning Engineering](https://www.springer.com/gp/book/9783319739500) - Geoff Hulten — Guide to engineering and operating software systems that rely on machine learning.
- [Building Machine Learning Powered Applications](https://www.oreilly.com/library/view/building-machine-learning/9781492045106/) - Emmanuel Ameisen — Walks through taking a machine learning product from idea to deployed application.
- [Data Mining: Concepts and Techniques](https://www.elsevier.com/books/data-mining/han/978-0-12-381479-1) - Jiawei Han, Micheline Kamber, Jian Pei — Textbook on data mining concepts, algorithms and applications.
- [Data Science for Business](https://www.oreilly.com/library/view/data-science-for/9781449374273/) - Foster Provost, Tom Fawcett — Explains data-analytic thinking and core data mining ideas for business readers.
- [Data Science from Scratch](https://www.oreilly.com/library/view/data-science-from/9781492041122/) - Joel Grus — Teaches data science fundamentals by implementing algorithms in plain Python.
- [Data Visualization: A Practical Introduction](https://socviz.co) - Kieran Healy — Practical introduction to the principles and practice of data visualization with R and ggplot2.
- [Deep Learning](https://www.deeplearningbook.org) - Ian Goodfellow, Yoshua Bengio, Aaron Courville — Comprehensive textbook on deep learning foundations and methods, readable online.
- [Deep Learning: A Practitioner's Approach](https://www.oreilly.com/library/view/deep-learning-a/9781491914250/) - Josh Patterson, Adam Gibson — Practical guide to deep learning for enterprise practitioners, built around Deeplearning4j.
- [Deep Learning for Computer Vision](https://www.packtpub.com/product/deep-learning-for-computer-vision/9781788295628) - Rajalingappaa Shanmugamani — Guide to building image classification, detection and segmentation models with TensorFlow and Keras.
- [Deep Learning with Python](https://www.manning.com/books/deep-learning-with-python) - François Chollet — Practical introduction to deep learning using Keras, written by the library's creator.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) - Trevor Hastie, Robert Tibshirani, Jerome Friedman — Reference text on statistical learning methods, with a PDF from the authors.
- [Evaluating Machine Learning Models](https://www.oreilly.com/library/view/evaluating-machine-learning/9781492048756/) - Alice Zheng — Short report on metrics, validation and testing methods for machine learning models.
- [Feature Engineering for Machine Learning](https://www.oreilly.com/library/view/feature-engineering-for/9781491953235/) - Alice Zheng, Amanda Casari — Techniques for turning raw data into features that improve machine learning models.
- [Fundamentals of Deep Learning](https://www.oreilly.com/library/view/fundamentals-of-deep/9781491925607/) - Nikhil Buduma, Nicholas Locascio — Introduction to neural network architectures and training for readers new to deep learning.
- [Fundamentals of Machine Learning for Predictive Data Analytics](https://mitpress.mit.edu/books/fundamentals-machine-learning-predictive-data-analytics) - John D. Kelleher, Brian Mac Namee, Aoife D'Arcy — Textbook on core machine learning approaches with worked examples.
- [Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow](https://www.oreilly.com/library/view/hands-on-machine-learning/9781492032632/) - Aurélien Géron — Practical introduction to machine learning and neural networks with worked Python examples.
- [The Hundred-Page Machine Learning Book](https://themlbook.com) - Andriy Burkov — Concise overview of core machine learning concepts and algorithms.
- [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/mackay/itila/) - David J.C. MacKay — Textbook linking information theory, Bayesian inference and learning algorithms, available online.
- [Introduction to Machine Learning with Python](https://www.oreilly.com/library/view/introduction-to-machine/9781449369880/) - Andreas C. Müller, Sarah Guido — Practical introduction to machine learning with scikit-learn for Python users.
- [An Introduction to Statistical Learning](https://www.statlearning.com) - Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani — Accessible introduction to statistical learning, in R and Python editions.
- [Machine Learning: A Probabilistic Perspective](https://mitpress.mit.edu/books/machine-learning-1) - Kevin P. Murphy — Broad textbook treating machine learning from a probabilistic viewpoint.
- [Machine Learning in Action](https://www.manning.com/books/machine-learning-in-action) - Peter Harrington — Tutorial-style introduction to classic machine learning algorithms with Python implementations.
- [Machine Learning Yearning](https://www.deeplearning.ai/machine-learning-yearning/) - Andrew Ng — Short guide to structuring machine learning projects and diagnosing errors.
- [Natural Language Processing with Python](https://www.nltk.org/book/) - Steven Bird, Ewan Klein, Edward Loper — Introduction to text processing and NLP using the NLTK library, readable online.
- [Neural Networks and Deep Learning](https://neuralnetworksanddeeplearning.com) - Michael Nielsen — Online book explaining neural networks and backpropagation from first principles.
- [Pattern Recognition and Machine Learning](https://www.springer.com/gp/book/9780387310732) - Christopher M. Bishop — Standard graduate text on probabilistic approaches to pattern recognition and machine learning.
- [Practical Deep Learning for Cloud, Mobile, and Edge](https://www.oreilly.com/library/view/practical-deep-learning/9781492034858/) - Anirudh Koul, Siddha Ganju, Meher Kasam — Hands-on guide to building and deploying deep learning applications on varied hardware.
- [Practical Statistics for Data Scientists](https://www.oreilly.com/library/view/practical-statistics-for/9781491952955/) - Peter Bruce, Andrew Bruce — Statistical concepts and methods most relevant to data science practice.
- [Predictive Analytics: The Power to Predict Who Will Click, Buy, Lie, or Die](https://www.wiley.com/en-us/Predictive+Analytics%3A+The+Power+to+Predict+Who+Will+Click%2C+Buy%2C+Lie%2C+or+Die%2C+2nd+Edition-p-9781119145677) - Eric Siegel — Non-technical account of how predictive models are used in business and government.
- [Probabilistic Graphical Models: Principles and Techniques](https://mitpress.mit.edu/books/probabilistic-graphical-models) - Daphne Koller, Nir Friedman — Comprehensive reference on Bayesian and Markov networks, inference and learning.
- [Programming Collective Intelligence](https://www.oreilly.com/library/view/programming-collective-intelligence/9780596529321/) - Toby Segaran — Classic introduction to recommender systems, clustering and other machine learning techniques for web data.
- [Python Data Science Handbook](https://jakevdp.github.io/PythonDataScienceHandbook/) - Jake VanderPlas — Guide to NumPy, pandas, Matplotlib and scikit-learn, readable online.
- [Python for Data Analysis](https://www.oreilly.com/library/view/python-for-data/9781491957653/) - Wes McKinney — Guide to data wrangling with pandas and NumPy by the creator of pandas.
- [Python Machine Learning](https://www.packtpub.com/product/python-machine-learning-third-edition/9781789955750) - Sebastian Raschka, Vahid Mirjalili — Hands-on guide to machine learning and deep learning with scikit-learn and TensorFlow.
- [R for Data Science](https://r4ds.hadley.nz) - Hadley Wickham, Mine Çetinkaya-Rundel, Garrett Grolemund — Guide to importing, tidying, transforming and visualizing data with R.
- [R Graphics Cookbook](https://r-graphics.org) - Winston Chang — Recipes for producing data graphics in R with ggplot2, readable online.
- [Reinforcement Learning: An Introduction](https://mitpress.mit.edu/books/reinforcement-learning-second-edition) - Richard S. Sutton, Andrew G. Barto — Foundational textbook on reinforcement learning ideas and algorithms.
- [Text Mining with R](https://www.tidytextmining.com) - Julia Silge, David Robinson — Tidy-data approach to text analysis in R, readable online.
- [Think Bayes](https://greenteapress.com/wp/think-bayes/) - Allen B. Downey — Introduction to Bayesian statistics through Python code rather than heavy mathematics.
- [Think Stats](https://greenteapress.com/wp/think-stats-2e/) - Allen B. Downey — Introduction to exploratory data analysis and statistics using Python.
- [Understanding Machine Learning: From Theory to Algorithms](https://www.cambridge.org/core/books/understanding-machine-learning/7D30FE3BDF3FCFC6C3C9C6A9AFD67F43) - Shai Shalev-Shwartz, Shai Ben-David — Rigorous introduction to the theory behind machine learning algorithms.

### Interactive tools

- [AI Experiments with Google](https://experiments.withgoogle.com/collection/ai) - Google's showcase of small interactive experiments demonstrating machine learning in art, music and language.
- [Google Colab](https://colab.research.google.com) - Hosted Jupyter notebook service from Google with access to GPUs for learning and prototyping.
- [Kaggle](https://www.kaggle.com) - Data science community with competitions, public datasets, hosted notebooks and short courses.
- [TensorFlow Playground](https://playground.tensorflow.org) - Browser-based visualization for experimenting with small neural networks and their hyperparameters.

### Study & tutoring tools

- [Duolingo Max](https://www.duolingo.com) - Duolingo subscription tier adding conversation practice and answer explanations powered by language models.
- [Khanmigo](https://www.khanmigo.ai) - Khan Academy's tutor and teaching assistant that guides students through problems instead of giving answers.
- [LearnClash](https://learnclash.com) - Quiz game with one-on-one duels on any topic, player rankings and spaced repetition.
- [Learnly AI](https://learnlyai.co.uk) - Study assistant for students offering note-taking, essay help and presentation generation.
- [Slate](https://slateup.ai) - Generates a course on a chosen topic and simulates AI classmates that ask questions and quiz the learner.
- [StudyArena](https://studyarena.com) - Lets students compare three unlabeled AI answers to a question, vote, and then see which models wrote them.

### Student & educator offers

- [AI Engineer Pack](https://www.aiengineerpack.com) - ElevenLabs-run bundle of credits and trials from AI developer-tool companies for people building AI projects.
- [AI Student Pack](https://aistudentpack.com/waitlist) - ElevenLabs-organized bundle of discounted or complimentary AI tool subscriptions for verified students.
- [AWS Educate](https://aws.amazon.com/education/awseducate/) - Amazon's learning program with self-paced cloud and AI courses, hands-on labs and digital badges for new learners.
- [Azure for Students](https://azure.microsoft.com/en-us/free/students) - Microsoft program that gives verified students Azure credit and access to selected cloud and AI services.
- [GitHub Student Developer Pack](https://education.github.com/pack) - Bundle for verified students that includes GitHub Pro, a student tier of GitHub Copilot and partner offers for cloud and developer tools.
- [Google AI Pro for Students](https://gemini.google/students/) - Time-limited Google offer giving verified college students a year of its paid AI plan, including Gemini, NotebookLM and extra storage.
- [JetBrains Student Pack](https://www.jetbrains.com/academy/student-pack/) - Educational license giving verified students and teachers access to JetBrains IDEs such as PyCharm, IntelliJ IDEA and WebStorm.
- [Frontier](https://frontierresearch.co/pro?utm_source=awesome-ai-tools&utm_medium=partner&utm_campaign=jan2027-partner-unlock) - OpenAlex, ORCID, and Crossref citation impact (FWCI), h-index percentiles, BibTeX verification, and retraction checks. Free web checks plus 50% off Frontier Pro ($9.50 for the first month, then $19/month, or $95 for the first year, then $190/year) and dated Citation Evidence Reports ($49 to $24.50) for students, PhDs, and educators with code `ACADEMIC50` ([Get the citation report](https://frontierresearch.co/pro?promo=ACADEMIC50&item=report&via=awesome-ai-tools&utm_source=awesome-ai-tools&utm_medium=partner&utm_campaign=jan2027-partner-unlock#plans)).

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## LLMOps & Infrastructure

<img src="assets/icons/infra.svg" width="28" height="28" align="absmiddle" alt=""> *Build, evaluate, deploy and pay for AI systems.*

**In this section:** [Observability & evaluation](#observability--evaluation) · [RAG, memory & data](#rag-memory--data) · [GPU clouds & compute](#gpu-clouds--compute) · [Deployment & serving](#deployment--serving) · [ML frameworks & platforms](#ml-frameworks--platforms) · [Billing & cost tracking](#billing--cost-tracking)

### Observability & evaluation

- [agenttrace](https://github.com/luoyuctl/agenttrace) - Terminal dashboard for tracking cost, tokens, latency and failures of AI coding agent sessions. `open source`
- [AIWatch](https://ai-watch.dev) - Status dashboard tracking uptime and incidents across major AI services, with webhook alerts.
- [Arize Phoenix](https://phoenix.arize.com) - Self-hostable tracing and evaluation tool for LLM applications built on OpenTelemetry. `self-hosted`
- [Braintrust](https://www.braintrust.dev) - Evaluation and observability platform for scoring, comparing and monitoring LLM applications and agents.
- [DeepEval](https://github.com/confident-ai/deepeval) - Open-source Python framework for unit-testing LLM outputs with ready-made and custom evaluation metrics. `open source`
- [Future AGI](https://github.com/future-agi/future-agi) - Self-hostable LLMOps platform combining tracing, evaluations, simulations, datasets, a gateway and guardrails. `open source` `self-hosted`
- [Helicone](https://www.helicone.ai) - Open-source LLM observability platform and gateway for logging, cost tracking and debugging requests. `open source`
- [Langfuse](https://langfuse.com) - Open-source platform for tracing, evaluating and managing prompts for LLM applications, available hosted or self-hosted. `open source` `self-hosted`
- [LangSmith](https://www.langchain.com/langsmith) - Platform for tracing, evaluating, monitoring and deploying LLM applications and agents, with or without LangChain.
- [Promptfoo](https://www.promptfoo.dev) - Open-source CLI and library for testing prompts and agents and for automated red teaming of LLM applications. `open source`
- [Respan](https://www.respan.ai) - LLM engineering platform with tracing, evaluations, prompt management and a multi-provider gateway.
- [Sherlocks AI](https://www.sherlocks.ai) - AI SRE agent that investigates production alerts across cloud and Kubernetes environments and reports root-cause evidence in Slack.
- [Weights & Biases](https://wandb.ai) - Platform for tracking machine-learning experiments, managing models and tracing LLM applications with Weave.
- [WFGY](https://github.com/onestardao/WFGY) - Open-source reference map and checklists of common failure modes for debugging RAG pipelines and LLM agents. `open source`

### RAG, memory & data

- [Chroma](https://www.trychroma.com) - Open-source embedding database for retrieval in LLM applications that runs embedded or as a self-hosted server. `open source` `self-hosted`
- [Firecrawl](https://www.firecrawl.dev) - API and open-source crawler that turns websites into clean Markdown or structured data for LLM applications and agents. `open source`
- [Gestell](https://gestell.ai) - Converts unstructured data into structured, searchable databases for retrieval by AI applications.
- [LanceDB](https://lancedb.com) - Open-source embedded vector database built on the Lance columnar format for multimodal AI data. `open source` `self-hosted`
- [LlamaIndex](https://www.llamaindex.ai) - Data framework for connecting LLM applications to documents and databases through ingestion, indexing and retrieval. `open source`
- [Loom (ClickHouse)](https://github.com/ClickHouse/loom) - Self-hosted MCP server from ClickHouse that gives coding agents shared memory, document search and a code index. `open source` `self-hosted`
- [Mem0](https://mem0.ai) - Memory layer that stores and retrieves user and session context for AI assistants and agents. `open source`
- [MemPalace](https://github.com/milla-jovovich/mempalace) - Local memory system for AI assistants that organizes stored conversations using a memory-palace structure. `open source` `self-hosted`
- [Milvus](https://milvus.io) - Open-source distributed vector database built for large-scale similarity search, with a managed version from Zilliz. `open source` `self-hosted`
- [pgvector](https://github.com/pgvector/pgvector) - Open-source PostgreSQL extension that adds vector types, similarity search and approximate indexes. `open source` `self-hosted`
- [Pinecone](https://www.pinecone.io) - Managed vector database for semantic search and retrieval in AI applications.
- [Qdrant](https://qdrant.tech) - Open-source vector search engine written in Rust, offered self-hosted and as a managed cloud. `open source` `self-hosted`
- [Reducto](https://reducto.ai) - Document parsing and extraction API that turns PDFs, scans and spreadsheets into structured data for LLM pipelines.
- [SwarmVault](https://github.com/swarmclawai/swarmvault) - Local-first tool that compiles source documents into a persistent Markdown wiki and knowledge graph with an MCP server. `open source` `self-hosted`
- [url-to-md](https://github.com/MrDwarf7/url-to-md) - Service that converts a web page into clean Markdown for use as LLM input. `open source`
- [Weaviate](https://weaviate.io) - Open-source vector database with hybrid search, available self-hosted or as a managed cloud service. `open source` `self-hosted`

### GPU clouds & compute

- [Amazon EC2](https://aws.amazon.com/ec2/) - Amazon's cloud compute service, including GPU instance families for model training and inference.
- [Azure GPU Virtual Machines](https://azure.microsoft.com/en-us/services/virtual-machines/gpu/) - GPU-accelerated virtual machines on Microsoft Azure for AI training, inference and visualization.
- [CoreWeave](https://www.coreweave.com) - Cloud provider specializing in large-scale GPU infrastructure for AI training and inference.
- [Crusoe](https://www.crusoe.ai) - AI infrastructure company that builds data centers and rents GPU compute through its own cloud.
- [Google Compute Engine](https://cloud.google.com/compute) - Google Cloud virtual machines with attachable GPUs for machine learning workloads.
- [Kaggle Notebooks](https://www.kaggle.com/code) - Hosted Jupyter notebooks with a weekly quota of GPU time for experiments and competitions.
- [Lambda](https://lambda.com) - GPU cloud offering on-demand instances and reserved clusters for AI training and inference.
- [Nebius](https://nebius.com) - Publicly listed AI cloud providing GPU clusters and managed services for training and inference.
- [Paperspace (DigitalOcean)](https://www.digitalocean.com/solutions/paperspace-joins-digitalocean) - GPU cloud acquired by DigitalOcean in 2023; its notebooks and machines continue under DigitalOcean's AI and GPU offerings.
- [Vast.ai](https://vast.ai) - Marketplace for renting GPU compute from independent hosts and data centers.

### Deployment & serving

- [Baseten](https://www.baseten.co) - Platform for deploying and scaling custom and open-weight models in production with dedicated inference infrastructure.
- [FastChat](https://github.com/lm-sys/FastChat) - Open platform from LMSYS for training, serving and evaluating LLM chatbots, with OpenAI-compatible APIs and a web UI. `open source` `self-hosted`
- [KubeStellar Console](https://github.com/kubestellar/console) - Multi-cluster Kubernetes dashboard with an MCP server that lets AI agents query and manage clusters. `open source` `self-hosted`
- [Modal](https://modal.com) - Serverless cloud for running Python functions, model inference, training jobs and sandboxes on on-demand GPUs.

### ML frameworks & platforms

- [DataRobot](https://www.datarobot.com) - Enterprise platform for building, deploying and governing predictive and generative AI applications.
- [Edge Impulse](https://edgeimpulse.com) - Platform for building and optimizing machine learning models for microcontrollers and edge devices.
- [IBM watsonx](https://www.ibm.com/watsonx) - IBM's enterprise AI platform for building, tuning, deploying and governing models and assistants.
- [JAX](https://github.com/jax-ml/jax) - Open-source Python library for high-performance numerical computing with automatic differentiation and JIT compilation. `open source`
- [Keras](https://keras.io) - High-level deep learning API that runs on top of JAX, TensorFlow or PyTorch. `open source`
- [MLflow](https://mlflow.org) - Open-source platform for experiment tracking, model registry, evaluation and tracing of ML and generative AI applications. `open source` `self-hosted`
- [NVIDIA AI](https://www.nvidia.com/en-us/ai/) - NVIDIA's AI platform spanning GPUs, software libraries, inference microservices and models for training and deployment.
- [NVIDIA NGC](https://www.nvidia.com/en-us/gpu-cloud/) - NVIDIA's catalog of GPU-optimized containers, pretrained models and SDKs for AI workloads.
- [PyTorch](https://pytorch.org) - Open-source deep learning framework with dynamic computation graphs, used for most current model research and training. `open source`
- [scikit-learn](https://scikit-learn.org) - Open-source Python library for classical machine learning, including classification, regression, clustering and model selection. `open source`
- [TensorFlow](https://www.tensorflow.org) - Open-source machine learning framework from Google for training and deploying models across servers, browsers and devices. `open source`
- [Transformers](https://github.com/huggingface/transformers) - Open-source Python library providing model definitions and pipelines for text, vision, audio and multimodal models. `open source`

### Billing & cost tracking

- [BurnRate](https://getburnrate.io) - Local-first analytics for AI coding spend across tools such as Claude Code, Cursor, Codex and Copilot.
- [Credyt](https://credyt.ai) - Usage-based billing and cost tracking infrastructure for AI products.
- [TokenTracker](https://github.com/xiufengsun/TokenTracker) - Local tracker that reads the logs of AI coding agents to report token usage and estimated cost across tools. `open source`
- [WhereMyTokens](https://github.com/jeongwookie/WhereMyTokens) - Windows tray app that monitors Claude Code token usage, cost and rate limits from local session files. `open source`

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Security, Safety & Detection

<img src="assets/icons/security.svg" width="28" height="28" align="absmiddle" alt=""> *Defensive tooling for AI systems, AI-assisted reverse engineering and detection of AI-generated content.*

**In this section:** [AI security & guardrails](#ai-security--guardrails) · [Reverse engineering](#reverse-engineering) · [AI content detection](#ai-content-detection)

### AI security & guardrails

- [BlackVault](https://github.com/venkat22022202/black-vault) - Proxy gateway that issues revocable tokens to agents and injects real provider API keys server-side. `open source` `self-hosted`
- [garak](https://github.com/NVIDIA/garak) - Open-source vulnerability scanner that probes LLMs for jailbreaks, prompt injection, data leakage and other failure modes. `open source`
- [Lakera](https://www.lakera.ai) - Runtime protection for LLM applications that detects prompt injection, data leakage and unsafe content, plus red-teaming services.
- [LochBot](https://lochbot.com) - Browser tool that checks LLM system prompts against known prompt-injection patterns and suggests fixes.
- [NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails) - Open-source toolkit for adding programmable input, output and dialogue guardrails to LLM-based applications. `open source`
- [OWASP GenAI Security Project](https://genai.owasp.org) - Community project publishing the OWASP Top 10 for LLM Applications, a Top 10 for agentic applications and related guidance.
- [PyRIT](https://github.com/microsoft/PyRIT) - Open-source framework from Microsoft's AI Red Team for automating security and safety testing of generative AI systems. `open source`

### Reverse engineering

These tools are for software you own or are authorized to analyze. Install them only from the official repositories linked here; copies of popular projects have been used to spread malware.

- [Awesome Reverse Engineering](https://github.com/morluto/awesome-reverse-engineering) - Curated list of reverse-engineering tools and learning resources for binaries, apps, firmware, formats and protocols.
- [GhidraMCP](https://github.com/LaurieWired/GhidraMCP) - MCP server that lets AI assistants drive Ghidra to decompile and analyze binaries. `open source`
- [IDA Pro MCP](https://github.com/mrexodia/ida-pro-mcp) - MCP server that connects the IDA Pro disassembler to AI assistants for assisted binary analysis. `open source`
- [REA (Reverse Engineer Anything)](https://github.com/morluto/rea) - CLI and MCP server that lets coding agents inspect and reverse engineer software, from app behavior down to native binaries. `open source`

### AI content detection

- [AI or Not](https://www.aiornot.com) - Detects whether images, audio, video or text were likely generated by AI.
- [Content Credentials (C2PA)](https://contentcredentials.org) - Open standard and verification tools for attaching tamper-evident provenance metadata to images, video and audio.
- [Copyleaks](https://copyleaks.com) - Plagiarism and AI-content detection for text and code across many languages, with an API.
- [GPTZero](https://gptzero.me) - Detects likely AI-written text for educators and publishers, with sentence-level highlighting.
- [Originality.ai](https://originality.ai) - AI-text detection, plagiarism and fact-checking tool aimed at publishers and content teams.
- [Pangram](https://www.pangram.com) - AI-text detector for educators, publishers and trust-and-safety teams.
- [SynthID Detector](https://deepmind.google/models/synthid/) - Google's watermarking system and portal for checking whether media carries a SynthID watermark.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Hardware & Robotics

<img src="assets/icons/hardware.svg" width="28" height="28" align="absmiddle" alt=""> *Edge AI boards, consumer devices, robots and the software that drives them.*

**In this section:** [Edge AI & dev boards](#edge-ai--dev-boards) · [Consumer AI devices](#consumer-ai-devices) · [Robots](#robots) · [Robot AI models & software](#robot-ai-models--software)

### Edge AI & dev boards

- [Arduino Nicla Vision](https://docs.arduino.cc/hardware/nicla-vision/) - Small Arduino board with a camera, microphone and motion sensors for low-power machine vision at the edge.
- [Espressif ESP32-S3](https://www.espressif.com/en/products/socs/esp32-s3) - Low-cost Wi-Fi and Bluetooth microcontroller with vector instructions for small on-device ML models.
- [Google Coral](https://coral.ai) - Google's edge AI platform: Edge TPU boards and accelerators plus the newer Coral NPU design.
- **Kendryte K210** - Low-cost dual-core RISC-V chip with a neural network accelerator, found on boards for small vision and audio models.
- [Khadas VIM3](https://www.khadas.com/vim3) - Single-board computer with a built-in neural processing unit for edge inference projects.
- [Luxonis OAK (DepthAI)](https://www.luxonis.com) - Cameras that combine depth sensing with on-device neural inference, programmed through the DepthAI library.
- [NVIDIA Jetson](https://developer.nvidia.com/embedded-computing) - NVIDIA's family of embedded computers and developer kits for running AI models on robots and edge devices.
- [NVIDIA Jetson Orin Nano Super Developer Kit](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/) - Compact NVIDIA developer board for running generative AI, vision and robotics workloads at the edge.
- [OpenMV Cam](https://openmv.io) - MicroPython-programmable camera boards for low-power machine vision projects.
- [Raspberry Pi](https://www.raspberrypi.com) - Single-board computers with official AI add-ons such as the AI HAT+ and AI Camera for on-device inference.
- [Raspberry Pi AI HAT+](https://www.raspberrypi.com/products/ai-hat-plus-2/) - Add-on accelerator boards for Raspberry Pi 5 that run vision and small generative models on-device.
- [Seeed Studio XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) - Thumb-sized ESP32-S3 board with a camera and microphone for TinyML vision and audio projects.

### Consumer AI devices

- [Amazon Echo (Alexa+)](https://www.amazon.com/Meet-the-new-Alexa/dp/B0DCCNHWV5) - Amazon's smart speakers and displays running its Alexa+ assistant.
- [Bee](https://bee.computer) - Amazon's wearable and phone-attached recorders that turn conversations and calls into summaries, reminders and to-dos.
- [Brilliant Labs Halo](https://www.brilliant.xyz/products/halo) - Lightweight AI glasses with a small color display, built on open-source software.
- [Even Realities G2](https://www.evenrealities.com/smart-glasses) - Camera-free smart glasses with an in-lens display for AI prompts, live translation, teleprompting and notifications.
- [Friend](https://www.friend.com) - Wearable pendant that listens throughout the day and converses as an always-on AI companion.
- [Google Home Speaker](https://store.google.com/product/google_home_speaker) - Google's smart speaker built for the Gemini for Home voice assistant.
- [Looki L1](https://www.looki.ai/products/looki-l1) - Clip-on wearable camera that records moments through the day and turns them into summaries and journals.
- [Meta AI glasses](https://www.meta.com/ai-glasses/) - Ray-Ban Meta, Oakley Meta and Meta Ray-Ban Display glasses with cameras, speakers and the Meta AI assistant.
- [Muse Charm](https://www.meta.com/muse-charm/) - Meta's pocket-sized device for its Muse AI agent, with voice control, cameras, a small screen and cellular connectivity.
- [NVIDIA DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) - Compact desktop computer with a large pool of unified memory for running and fine-tuning large models locally.
- [NVIDIA GeForce RTX GPUs](https://www.nvidia.com/en-us/geforce/graphics-cards/) - Consumer graphics cards widely used for running and fine-tuning models locally.
- [Omi](https://www.omi.me) - Wearable conversation recorder and assistant with open-source hardware, firmware and apps. `open source`
- [Pebble Index 01](https://repebble.com/index) - Smart ring with a button that records voice notes and transcribes them on your phone, with no charging or subscription.
- [Plaud](https://www.plaud.ai) - Wearable and card-sized voice recorders that transcribe and summarize meetings and conversations.
- [Rabbit r1](https://www.rabbit.tech) - Handheld assistant device with a push-to-talk button, camera and agent features.
- [Rokid Glasses](https://global.rokid.com) - AI glasses with an in-lens display for live translation, captions and navigation, plus a display-free Style model.
- [Sandbar Stream](https://www.sandbar.com/stream) - Voice ring paired with a conversational notes app for capturing and talking through thoughts.
- [SwitchBot AI MindClip](https://us.switch-bot.com/products/switchbot-ai-mindclip) - Clip-on voice recorder that transcribes and summarizes conversations and extracts to-dos.
- [Xreal Aura](https://www.xreal.com) - Xreal's Android XR display glasses with Google's Gemini assistant built in.

### Robots

- [1X NEO](https://www.1x.tech/discover/neo-home-robot) - Humanoid home robot from 1X sold by early-access order or subscription; a remote human operator can step in for tasks it cannot do alone.
- [AgiBot](https://agibot.com) - Chinese maker of humanoid robots for industrial, service and entertainment use, and one of the largest humanoid vendors by shipments.
- [Agility Robotics Digit](https://www.agilityrobotics.com) - Bipedal humanoid robot deployed in warehouses and factories for tasks such as moving totes.
- [ANYbotics ANYmal](https://www.anybotics.com) - Autonomous quadruped robot for routine inspection of industrial sites such as energy, chemical and mining plants.
- [Apptronik Apollo](https://apptronik.com) - Humanoid robot for warehouse, manufacturing and retail work such as picking, packing and moving materials.
- [Boston Dynamics Atlas](https://bostondynamics.com/atlas/) - Electric humanoid robot for industrial tasks, now built as a product for early customers.
- [Boston Dynamics Spot](https://bostondynamics.com/products/spot/) - Quadruped robot for industrial inspection, site monitoring and research, with a programmable API and payload mounts.
- [Figure AI](https://www.figure.ai) - Robotics company building general-purpose humanoid robots for industrial and household work.
- [Ghost Robotics Vision 60](https://www.ghostrobotics.io/vision60) - Ruggedized quadruped robot built for defense, security and outdoor industrial use in harsh terrain.
- [Microduck](https://pollen-robotics.com/microduck/) - Small duck-shaped biped robot from Pollen Robotics and Hugging Face for training and testing reinforcement-learning policies, with an open-source SDK.
- [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini) - 3D-printable miniature biped inspired by Disney's BDX droid, taught to walk with reinforcement learning. `open source`
- [Reachy Mini](https://pollen-robotics.com/reachy-mini/) - Desktop robot kit from Pollen Robotics and Hugging Face for building conversational and interactive AI apps, with an open-source SDK.
- [SO-101](https://github.com/TheRobotStudio/SO-ARM100) - 3D-printable robot arm from The Robot Studio and Hugging Face, widely used as a low-cost way into robot learning. `open source`
- [Tesla Optimus](https://www.tesla.com/AI) - Humanoid robot developed by Tesla for factory and general-purpose tasks; in early production and not on public sale.
- [UBTECH Walker S2](https://www.ubtrobot.com/en/humanoid/products/walker-s2) - Industrial humanoid robot from UBTECH that swaps its own batteries to keep working on factory lines.
- [Unitree Aliengo](https://www.unitree.com/products/aliengo) - Mid-size quadruped robot from Unitree aimed at research and industrial payload work, with a programming API.
- [Unitree B2](https://www.unitree.com/b2) - Industrial quadruped robot for inspection, rescue and heavy-payload work; successor to the B1.
- [Unitree Go2](https://www.unitree.com/go2) - Consumer and research quadruped robot with lidar-based perception and an SDK for custom development; successor to the Go1.
- [Unitree humanoids (G1, H1, H2, R1)](https://www.unitree.com) - Unitree's humanoid robots for research and development, from the compact R1 and G1 to the full-size H series.

### Robot AI models & software

- [Gemini Robotics](https://deepmind.google/models/gemini-robotics/) - Google DeepMind's vision-language-action and embodied-reasoning models for controlling robots.
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) - NVIDIA's framework for training robot policies in simulation, built on Isaac Sim.
- [LeRobot](https://github.com/huggingface/lerobot) - Hugging Face's library of models, datasets and tools for robot learning, with support for low-cost arms and humanoids. `open source`
- [MuJoCo](https://github.com/google-deepmind/mujoco) - Physics simulator from Google DeepMind widely used to train and test robot control policies. `open source`
- [NVIDIA Isaac GR00T](https://developer.nvidia.com/isaac/gr00t) - NVIDIA's open foundation models and tools for generalist humanoid robots, turning language and camera input into actions.
- [openpi](https://github.com/Physical-Intelligence/openpi) - Physical Intelligence's open robot foundation models, with code for inference and fine-tuning on your own robot data. `open source`

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Specialized & Industry Tools

<img src="assets/icons/specialized.svg" width="28" height="28" align="absmiddle" alt=""> *Tools built for one profession or niche.*

**In this section:** [Legal & compliance](#legal--compliance) · [Lifestyle & personal](#lifestyle--personal) · [Other niches](#other-niches)

### Legal & compliance

- [ISMS Copilot](https://www.ismscopilot.com) - Assistant for security and compliance teams working with ISO 27001, SOC 2, NIS 2, GDPR and DORA frameworks.

### Lifestyle & personal

- [Aurcue](https://www.aurcue.com) - Style assistant that suggests colors, outfits, hairstyles and glasses from a single photo.
- [Misread](https://misread.io) - Scans messages and emails for manipulation tactics such as gaslighting and flags the patterns it finds.
- [Songs Like X](https://songslikex.com) - Builds playlists of similar tracks from a song you choose and saves them to Spotify.

### Other niches

- [AI for Biz](https://aiforbiz.co) - Suggests possible AI use cases for a business based on a short description of it.
- [Levity](https://levity.ai) - Automates email and phone workflows for freight brokers and logistics teams, such as quoting, order entry and tracking.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Directories, Communities & Resources

<img src="assets/icons/directories.svg" width="28" height="28" align="absmiddle" alt=""> *Other places to discover tools and keep up.*

**In this section:** [Tool directories](#tool-directories) · [Communities & newsletters](#communities--newsletters) · [Lists & references](#lists--references) · [Prompt libraries](#prompt-libraries)

### Tool directories

- [aimatchpro](https://aimatch.pro) - Directory website for searching and discovering AI tools.
- [AssistantHunt](https://assistanthunt.com) - Directory for discovering custom GPTs and AI assistants.
- [BestAIFor.com](https://bestaifor.com) - Directory of AI tools and apps organized by use case.
- [bestAIpacks](https://bestaipacks.com) - Directory of AI tools organized by category with reviewed picks.
- [Free AI Tools JP](https://free-ai-tools.jp) - Japanese-language collection of browser-based AI tools for text, images, transcription and contract review.
- [Future Tools](https://www.futuretools.io) - Searchable directory of AI tools with news and a newsletter, curated by Matt Wolfe.
- [StackBuilt](https://stackbuilt.co) - Curated AI tool stacks and reviews aimed at solo founders.

### Communities & newsletters

- [Build Club](https://www.buildclub.ai) - Community and learning platform for people building AI products, with courses, events and project showcases.

### Lists & references

- [Awesome AI Startups](https://github.com/nowork-studio/awesome-ai-startups) - Curated list of bootstrapped, pre-seed and angel-funded AI products built by independent founders.

### Prompt libraries

- [agentic-ai-prompt-research](https://github.com/Leonxlnx/agentic-ai-prompt-research) - Collection of notes and prompt patterns on how agentic coding assistants structure their prompts and workflows.
- [BotDirectory](https://botdirectory.ai) - Directory of ready-to-use prompts for scheduled AI-agent workflows, organized by use case and required integrations. `open source`
- [Gemini Omni Prompts](https://geminiomniprompts.org) - Unofficial prompt library with source-cited examples for Google's Gemini Omni video model.

[Back to contents](#contents) · [Suggest an addition to this category](#contributing)

## Recently added

The latest additions from community pull requests. Each is described in its category.

- [AI Assistants & Chatbots](#ai-assistants--chatbots): Keiki, Slashspace
- [Foundation Models & APIs](#foundation-models--apis): Bifrost, Keenable
- [Coding & Development](#coding--development): Atomic Agent, Cate, Kleap, LoopTroop, Markstream, OrcaCode Review, squirrelscan
- [Agents & Automation](#agents--automation): AgentBox, API.market MCP Gateway, Buddy, Hexis, Heym, Incredible, Kortix, OrcaReplay, Orkas, Rakazo, Screenpipe, Skales, Vox Director
- [Open-Source & Local AI](#open-source--local-ai): Off Grid AI Desktop
- [Image Generation & Editing](#image-generation--editing): Illustro, Pixel Snapper, Raphael AI
- [Video Generation & Editing](#video-generation--editing): Artlist AI, Magic Hour, OpenShorts, Orkas VideoStudio, Tagshop AI, VideoGen
- [Audio, Music & Voice](#audio-music--voice): Cue, Lokutor, Speak AI
- [Writing & Content](#writing--content): DeepTranslate, NitroTranslate
- [Productivity & Collaboration](#productivity--collaboration): MemoryPlugin, Remio
- [Data, Analytics & Business](#data-analytics--business): Aural, Autotouch AI, Better Analyst, Frank
- [Education & Learning](#education--learning): StudyArena
- [LLMOps & Infrastructure](#llmops--infrastructure): Loom (ClickHouse), Reducto, Sherlocks AI, TokenTracker
- [Specialized & Industry Tools](#specialized--industry-tools): ISMS Copilot
- [Directories, Communities & Resources](#directories-communities--resources): BotDirectory

[Back to contents](#contents)

## AI Graveyard

AI products are discontinued, renamed and absorbed at a fast pace. [AI_GRAVEYARD.md](AI_GRAVEYARD.md) keeps a record of the ones that used to be on this list or were widely known, with a short note on what happened to each.

## Contributing

Corrections and well-chosen additions are welcome. The [contribution guidelines](CONTRIBUTING.md) have the full rules; the short version:

1. **Find the right place.** Open the category in [Contents](#contents) that matches what the tool produces or does, then pick the closest subsection. If nothing fits, say so in the pull request and suggest where it should go.
2. **Check it is not already listed.** Search the page for the product name and its domain.
3. **Add one line, in alphabetical order:** `- [Name](https://example.com) - One sentence saying what it does.`
4. **Open a pull request with one product in it.** Say how you are related to the tool and point to independent evidence that people use it.

Descriptions say what the tool does, without superlatives, prices or version numbers, and links go to the official home page with no referral or tracking parameters.

Found a dead link, a rebrand or a wrong description? [Open an issue](https://github.com/eudk/awesome-ai-tools/issues) or send a one-line fix. Fixes are reviewed before new submissions.

## Editorial policy

- **Inclusion is an editorial decision, not an endorsement.** A tool is listed when it is publicly usable today, is about AI, adds something the section does not already have, and can be vouched for by someone other than its maker.
- **Commercial products and self-submissions are welcome** on the same terms as everything else. There is no paid placement.
- **Not listed:** thin wrappers on domains borrowing another product's name, networks of near-identical sites, adult-content generators, gambling or trading schemes, fake-engagement services, and tools whose main purpose is to evade plagiarism or AI-content detection.
- **Descriptions are written by the maintainers** in a neutral voice and may differ from a vendor's own wording.
- **Entries are re-checked periodically.** Dead or absorbed products move to the graveyard; misleading entries are removed.
- **The list is generated from structured data**, which keeps formatting, ordering and links consistent.

## Disclaimer

This is an independent community project. It is not affiliated with, sponsored by or endorsed by any company or product listed here. AI products change quickly: names, features, availability and terms may differ from what is described, so check the official site before relying on a tool. Being listed says nothing about a tool's safety, privacy practices or fitness for a particular purpose; do your own evaluation, particularly before sharing personal or confidential data.

## Acknowledgments

Thank you to everyone who has contributed entries, fixes and reviews since 2023.

[![Contributors to awesome-ai-tools](https://contrib.rocks/image?repo=eudk/awesome-ai-tools)](https://github.com/eudk/awesome-ai-tools/graphs/contributors)

If the list is useful to you, you can [support its maintenance](https://www.buymeacoffee.com/eudk).

## License

[CC0 1.0 Universal](LICENSE). To the extent possible under law, the contributors have waived all copyright and related rights to this list.
