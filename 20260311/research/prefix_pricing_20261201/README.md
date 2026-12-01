# 受限前缀启发式定价原型

基于PackingSolver 0.1.1397列生成模板、原生矩形分支器和迭代束搜索，在普通Primal定价回调中测试至多两件的受限前缀。主问题给出的当前对偶收益和剩余需求直接进入原生单板实例。每次回调重新建立状态，前缀占用通过根节点父链保留。Dual定价保持上游矩形求解器的Benders分解路径。上游331份源码不作修改，来源与MIT许可证见third_party。

这是新增机制的受控研究接口。其前缀选择具有Pilot/束搜索的已有方法特征，不能仅凭集成实现主张独立创新。

## 三个模式

三组共用guide4、X方向、束宽8以及每次Primal定价的原生搜索展开上限。DIRECT从空根补全一次。PREFIX2沿原生guide每层保留最多两个根状态，到深度2分别补全。RANDOM2从当前原生合法子节点中按剩余副本数抽取类型，对抽中的类型使用同一guide下的最佳原生位置，最多保留两个不同前缀，随机种子1000。原生对称限制仍适用，随机组不代表从原始全部身份中无条件均匀抽样。候选不足深度2时保留终止状态。

两个前缀按剩余搜索展开额度分配预算。前缀准备展开额外计数，计入总时间。相同展开上限和总时限不代表相同实际展开量、补全次数或定价次数。

普通定价的knapsack_bound保留正无穷，前缀搜索不签发最优性或不可行证明。新板型是否具有负约化成本由上游主问题判断，不能直接把单板profit或池内板型数量解释为负约化成本列数。资源罚项由原生机制处理。

## 构建与调用

从项目根执行。需要CMake 3.28及以上和C++14工具链，构建会获取上游锁定依赖。

```sh
cmake -S research/native_prefix_session_20261130 -B /tmp/prefix-default-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/prefix-default-build --target prefix_session default_rectangle prefix_svc prefix_pricing -j 4
ctest --test-dir /tmp/prefix-default-build --output-on-failure
/tmp/prefix-default-build/prefix_pricing input.json seed.csv new_output_prefix PREFIX2 256 30
```

input.json是单一规格、无缺陷/卸货约束的上游bin-packing实例，seed.csv为同一实例的完整可行布局。程序检查需求、旋转、边界与非重叠，然后将相同初始板型同时交给列池及根松弛热启动。主问题采用HiGHS和上游有限差异搜索，关闭sequential feasibility以直接优化单规格板数。最终只有严格更少板的完整结果才能替换seed，平局保留seed。

30秒从读取输入前开始计量，预留最多3秒且不超过10%用于收尾。JSON中的elapsed_seconds在详细定价日志序列化之前采样，完整工人耗时应在外部计量。初始seed的生成时间不在该次运行中，不能声称30秒冷启动获得其板数。

输出整单.csv、汇总.json、逐次.pricing.json、逐板型.columns.json以及每个候选单板证书。输出前缀必须是新路径，候选证书已存在也会拒绝。初始板型数指seed分解所得模板数；unique_pool_patterns与new_pool_patterns是结束时上游回传池按类型计数向量去重的数量，后者相对seed签名。它们不等于全部历史候选数或负约化成本列数。

check_pricing.py检查六个合成运行的整单几何、需求、前缀保留、节点上限和已知最优值对应的界安全性，并拒绝重叠seed。其中随机前缀在已知可用一张的算例上仅找到两张，仍不能将两张当作下界。合成检查未触发Dual回调，Dual路线保留是实现事实，实测证明性能另需证据。

工厂证书与定价日志含私有尺寸、位置和内部类型映射，保留本地QA。公开仅含匿名计量。本轮F15以既有82张热启动，三组均82张，没有板数增量。

[F15固定试验](../../docs/development/prefix-pricing-20261201.md) · [方法来源与贡献](../../docs/development/method-provenance-20261201.md) · [上游许可证](../../third_party/packingsolver-0.1.1397/LICENSE)
