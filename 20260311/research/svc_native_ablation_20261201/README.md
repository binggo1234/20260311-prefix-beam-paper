# 原生SVC分层约简及收益引导对照

在上一轮逐板来源诊断之上，控制PackingSolver0.1.1397的现有参数；不新增排样启发式，不改正式第三方工作区或独立构造器。

| 模式 | 外层Reduction | SVC单板主搜索guides | 单板内部Reduction |
| --- | --- | --- | --- |
| BASE | 开 | 原生默认4、5 | 开 |
| OUTER_OFF | 关 | 原生默认4、5 | 开 |
| GUIDE4 | 开 | 4 | 开 |
| GUIDE5 | 开 | 5 | 开 |
| OUTER_OFF_GUIDE5 | 关 | 5 | 开 |
| OUTER_OFF_GUIDE5_INNER_OFF | 关 | 5 | 关（仅SVC单板入口） |

只将BASE与OUTER_OFF解释为外层约简模块的效果。它会连带改变SVC输入和基于该输入面积的初始收益，不是纯几何尺寸效应，也不是关闭全部预处理。GUIDE4/5仅设置SVC单板回调主搜索参数；内部约简可能调用其他辅助求解，不能声称整个程序禁用另一guide。OUTER_OFF_GUIDE5_INNER_OFF只额外关闭SVC单板入口Reduction，不影响其他求解入口的参数规则，也不称关闭全部预处理。自动后端/方向与逐板余料后处理保留，主轮廓/最大空闲空间队列上限仍128/16。

## 构建和调用

沿用[逐板诊断依赖与数据保管要求](../svc_board_trace_20261201/README.md)。需要CMake>=3.28、Python3、C++14、macOS/Linux及原生依赖。

```sh
python3 research/svc_native_ablation_20261201/prepare_ablation.py /absolute/qa/new_ablation_source
cmake -S research/svc_native_ablation_20261201 -B /absolute/qa/ablation_build -DCMAKE_BUILD_TYPE=Release -DPACKINGSOLVER_SOURCE_DIR=/absolute/qa/new_ablation_source
cmake --build /absolute/qa/ablation_build --target svc_native_ablation svc_trace_rectangle -j 3
ctest --test-dir /absolute/qa/ablation_build --output-on-failure
/absolute/qa/ablation_build/svc_native_ablation instance.json /absolute/qa/new_base 60 ON BASE
/absolute/qa/ablation_build/svc_native_ablation instance.json /absolute/qa/new_off 60 ON OUTER_OFF
/absolute/qa/ablation_build/svc_native_ablation instance.json /absolute/qa/new_g4 60 ON GUIDE4
/absolute/qa/ablation_build/svc_native_ablation instance.json /absolute/qa/new_g5 60 ON GUIDE5
python3 research/svc_native_ablation_20261201/audit_ablation.py /absolute/qa/new_base.svc_trace.json BASE /absolute/qa/new_base.json
```

第五个参数ON/OFF控制记录，第六个可选参数控制上述策略，省略第六个参数等同BASE。四种已有输出和同前缀锁沿用原诊断保护。新增experiment_policy在前缀锁内首次序列化到结果、标准输出及私有trace，记录根参数是否实际经过控制点、每次SVC单板回调实际收到的约简/guide/队列/后处理设置。策略只在进程开始选择一次。

自有default_rectangle入口增加仅在编译时定义的根参数钩子；普通构建没有该宏，行为保持。观测入口允许另命名复用。QA源副本仅在原SVC的单板回调调用optimize之前插入一个参数控制点，副本保留对应原版权与许可，记录补丁指纹并校验作用域。其他内部算法和辅助回调不插入控制点。它仍属于原生PackingSolver机制的诊断对照，不是本项目原创求解算法。

实际计算量依guide组合和约简结果而变；相同时限及队列上限不能写成相同评价次数。程序仍使用协作式预算，最后的trace/策略metadata输出计入外部进程耗时；正式调用应设置进程超时。audit_ablation还要求预注册模式与结果JSON，交叉核对两份策略元数据和modified标记，再核对参数、返回调用数及完整内部几何；原始模型桥接和最终CSV需另行核验，超出无类型删除/合并范围时不猜映射。继承标签及获胜频数不提供单机制因果证明。

[本次F15四组结果与限制](../../docs/development/svc-native-ablation-20261201.md)。guide4和guide5共同使用轮廓/收益比，本对照仅检验原生guide选择及guide5额外归一化，不是完整收益引导的开启/关闭消融。

[单板入口约简A/B及独立实现范围，2026-12-02](../../docs/development/svc-inner-reduction-20261202.md)：固定OUTER_OFF_GUIDE5作A，B指定OUTER_OFF_GUIDE5_INNER_OFF；两组同期完整82张，其他设置保持。
