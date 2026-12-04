# SVC单板受限前缀原型

在上游PackingSolver 0.1.1397 SVC的单板knapsack回调处接入前缀。直接调用上游SVC模板、原生矩形分支器与迭代束搜索。新增部分是单板前缀根状态选择、补全预算分配、候选记录及实验接口。构思具有Pilot/束搜索的已有方法特征，新增实现本身不证明独立创新。

三组共享同一原生后端：guide4、X方向、束宽8，每个单板子问题搜索展开上限由参数给出。DIRECT从空根补全一次。SINGLE/PAIR按原生guide分别保留最多两个深度1/2的前缀状态，然后分别补全，按上游当前profit选优交回SVC。候选不足指定深度时保留已达到的终止状态。所有需求满足后输出完整整单。当前固定一次SVC外层迭代和原始初始profit指数1.1，后续价值更新不会在第二轮求解中发挥作用。

前缀准备展开单列，计入总时间。相同搜索展开上限不代表相同实际展开量，根准备成本也不能忽略。每个子问题重新建立状态，避免跨剩余需求/profit变化复用错误缓存。全局仍以整单板数验收。

## 构建与调用

在项目根执行统一构建，第三方源码位于third_party目录。

```sh
cmake -S research/native_prefix_session_20261130 -B /tmp/prefix-default-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/prefix-default-build --target prefix_session default_rectangle prefix_svc prefix_pricing -j 4
ctest --test-dir /tmp/prefix-default-build --output-on-failure
/tmp/prefix-default-build/prefix_svc input.json new_output_prefix PAIR 256 30
```

input.json为单一规格、无缺陷/卸货约束的上游bin-packing实例。DIRECT/SINGLE/PAIR表示对照模式。256是每个单板子问题的搜索展开上限，需为至少2的偶数，两个候选按剩余额度分配。30为完整运行总限，包含读入、SVC、前缀和输出，预留最多3秒且不超过10%收尾。

输出JSON/整单CSV及.boards.json，每个候选单板CSV另存，用于独立核验需求、profit、前缀、朝向和几何。输出前缀应是新路径，已有输出会被拒绝。工厂完整证书包含私有尺寸和位置，保留在本地QA。公开仅含匿名计量。

[F15结果与限制](../../docs/development/single-board-prefix-svc-20261201.md) · [写作来源与贡献表](../../docs/development/method-provenance-20261201.md)

上游算法版权与MIT许可证见 ../../third_party/packingsolver-0.1.1397/LICENSE。自身新增机制需以对照实验建立增量，当前F15三组均84张。
