# tbphp/gpt-load 上游检查记录

本仓库是 [DabengBa/gpt-load](https://github.com/DabengBa/gpt-load)。检查游标仅表示已评估的范围，不表示合并上游主线或全量实现。

## 2026-12-13 · 选择性移植

从 `243874ff19e470ddaaaf921d4295bae7d412ac83`（不含）到 [f77e67d5](https://github.com/tbphp/gpt-load/commit/f77e67d552ced380a76dfc0c07945a04b2d0ab8c)（含），第一父链共 43 项。下次检查从该终点之后开始：

~~~sh
git log --first-parent --oneline f77e67d552ced380a76dfc0c07945a04b2d0ab8c..upstream/main
~~~

| 上游提交 | 本轮采纳范围 |
| --- | --- |
| #973 · 8c342863 | 仅 OpenRouter 保留对象型 provider 偏好，包括转换请求。 |
| #979 · cfc6a6da | 系统与分组的请求头缺省补充；不改变响应头规则。 |
| #1027 · e58628a9 | OpenAI 模型列表按可用目标逐字段取容量下界。 |
| #1028 · ef82e188 | 仅 Bifrost Core 1.18.0，保留本地传输观察和重试边界，不引入 CPA。 |

其余 39 项本轮未移植，包括 Azure Embeddings、503 重试策略及已在本地独立处理的 Responses 资源归属。未移植不等于本地缺少对应能力。
