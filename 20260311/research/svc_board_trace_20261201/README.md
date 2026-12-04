# 首轮SVC逐板路径诊断

此工具观测PackingSolver 0.1.1397原生SVC1的单板获胜标签和采用组合，不是新排样算法。它复用项目现有default_rectangle入口；原生SVC、预处理、自动后端选择、guide、方向、队列及余料后处理保持。

## 构建与调用

需要Git检出、Python3、C++14和CMake>=3.28，依赖及HiGHS与现有原生研究构建相同。工具目前使用POSIX文件接口，供macOS/Linux诊断。

```sh
python3 research/svc_board_trace_20261201/prepare_overlay.py /absolute/qa/svc-trace-native-source
cmake -S research/svc_board_trace_20261201 -B /absolute/qa/svc-trace-build -DCMAKE_BUILD_TYPE=Release -DPACKINGSOLVER_SOURCE_DIR=/absolute/qa/svc-trace-native-source
cmake --build /absolute/qa/svc-trace-build --target svc_trace_rectangle -j 3
ctest --test-dir /absolute/qa/svc-trace-build --output-on-failure
/absolute/qa/svc-trace-build/svc_trace_rectangle instance.json /absolute/qa/new_off 60 OFF
/absolute/qa/svc-trace-build/svc_trace_rectangle instance.json /absolute/qa/new_on 60 ON
python3 research/svc_board_trace_20261201/audit_trace.py /absolute/qa/new_on.svc_trace.json
```

ON/OFF均固定调用SVC1，使用同一协作式总预算和至多6秒/10%收尾预留，记录文件最终写出计入外部进程耗时。正式运行调用方仍应设置进程总超时。输出新增.svc_trace.json，不改变已有.json/.csv/.events.json格式。同前缀诊断进程由原子.trace_lock目录互斥；四种已有输出（含悬空符号链接）拒绝覆盖。异常退出可能留下锁，需核实无运行进程后手动移除。此锁不协调其他求解器入口或外部程序。

prepare_overlay只复制提交中指纹核验过的上游文件，保留对应版权许可，从Git提交读取LICENSE；拒绝在上游目录内创建目标。它仅在QA副本的rectangle/optimize.cpp和algorithms/sequential_value_correction.hpp中插入观测include及三处钩子，不修改正式第三方工作区。CMake核验副本清单、源码指纹、版权许可和钩子，拒绝直接链接未观测源目录。自有观测代码位于svc_trace.hpp；源副本及构建产物不要提交。

## 记录与核验范围

记录包括：进入SVC的内部模型；单板求解返回的最佳标签、局部至SVC内部类型映射、候选几何及剩余需求；实际采用板型、物理板范围和重复次数。求解时只收集内存记录，不修改解池、排序或候选。ON包含客户尺寸、坐标和内部类型，必须作为私有数据保管。

标签解析支持TS g … d … q …和TSMS n …，其他/空标签明确归为unknown，不猜测guide或方向。标签是返回解池条目的继承来源，可能经过预处理还原或余料后处理；不代表该guide单独产生全部坐标。q/n是该方案上报时的队列值，不是累计展开量，也不能证明其他搜索尝试多余。

audit_trace限定单SVC作用域、首轮、单板材，每次采用须消费恰好一个可行待匹配子问题，验证原类型映射后的内部几何、齐套、逐次剩余库存、收益和重复份数。全无记录可能表示预处理已经直接结束，不能冒充SVC追溯成功；合成集成测试单列该旁路。

内部模型可能经原生约简而改变尺寸/旋转标记，不能与工厂原始尺寸直接判等。audit_original_embedding API仅支持全部原类型存活、每ID需求不变、原始尺寸逐轴包含于内部尺寸的0.1.1397路径：按该版本约简器的幸存类型顺序映射，独立核验原始包络坐标，并比较最终CSV逐物理板类型数量。若删除/合并类型、改变板尺寸或逐ID需求不同，明确拒绝，需要单独记录约简映射。最终CSV的边界、尺寸、旋转、齐套和重叠仍应另行独立核验。

[本次F15结果与限制](../../docs/development/svc-board-trace-20261201.md)。客户原始数据不发布，整个原生路径及观测对象仍明确归属于[PackingSolver](https://github.com/fontanf/packingsolver)。
