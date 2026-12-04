# PackingSolver 原生前缀会话原型

基于官方 PackingSolver 0.1.1397 的 rectangle BranchingScheme 和上游迭代束搜索。新增会话生命周期、深度最多两层的固定前缀根节点复用、独立候选结果及计算量记录。原生 Instance 和分支器由会话持有；缓存以完整前缀类型、朝向、板号、整数坐标为键，限同一不可变订单/配置。全部需求按输入类型计数，调用方负责源零件身份映射。

## 构建与校验

需要 CMake 3.28+、C++14 编译器和上游固定版本源码。依赖按该源码的 extern/CMakeLists.txt 中固定版本获取。传入源码路径构建独立研究可执行文件。

```sh
cmake -S . -B build -DPACKINGSOLVER_SOURCE_DIR=/absolute/path/packingsolver-0.1.1397 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target prefix_session default_rectangle prefix_svc prefix_pricing -j 4
ctest --test-dir build --output-on-failure
```

验证脚本 check_native.py 还可直接接收二进制路径，执行19项原生检查。verification.json 为本轮结果。原始第三方源码包SHA256为 3da9b6082c9171e73bb8b3522b6ad66088a7df8412ef019f47644bef573b14e8。源码包构建需要其第三方依赖。

## Python 增量接口

```python
from client import NativePrefixSession

config = {
    "width": 100, "height": 60,
    "items": [[60, 60], [40, 60], [40, 20, 2]],
    "shared": True,
    "total_seconds": 10, "call_seconds": 2,
    "queue_width": 8, "node_limit": 1000,
}
with NativePrefixSession("build/prefix_session", config, "new_output_folder") as session:
    first = session.complete([
        {"type": 0, "rotate": False, "x": 0, "y": 0, "board": 1}
    ])
    second = session.complete([
        {"type": 0, "rotate": False, "x": 0, "y": 0, "board": 1},
        {"type": 1, "rotate": False, "x": 60, "y": 0, "board": 1},
    ])
```

items 的每行是包络宽高和可选副本数（默认1），允许90度旋转；type 从0开始，board 从1开始。坐标相对修边后的内板。会话全局截止时间持续计入 Python 选择候选的等待时间。各请求共享同一个原生进程，结束后保留输入、逐候选证书和计量JSON。输出目录需为新目录以保留既有结果。没有完整解时 complete 为 false、boards 为 null，不能当成零张布局。参数 shared=False 会在每个候选前重建原生分支器，用于同一进程内的独立调用对照。原生批量CLI为 prefix_session input.json output.json，配置另含 prefixes 数组。

## 范围

方向固定X，guide固定0。前缀必须能由原生插入生成，或符合给定新板原点占用的固定根构造。后者与上游 fixed_items 物化根状态的方式一致，允许原有构造器提前开启的第二张板，位置保持原样。原生树搜索后续主要处理当前板与新板，空间覆盖范围可能与原MaxRects解码器不同。每个完整结果仍须独立核验源需求、前缀占用、修边、刀具包络及非重叠。

复用对象为订单预处理和浅层根状态。补全搜索队列在每次请求中重新建立，搜索中断后的前沿尚未恢复。全局最好解用于记录，各候选的结果独立产生；没有拿其他前缀的布局替代当前前缀评分。该实现不改变主求解器默认入口。

[F15检查及实际限制](../../docs/development/native-prefix-session-results-20261130.md)。原生工厂结果对应加入流式传输前、补全核心相同的批量入口；后加的Python流式入口在合成用例核验。原生检查与主仓库Python测试分别计数。

PackingSolver及其依赖算法归原作者所有，依据MIT许可证使用。引用来源和版权保留在上游源码中，本目录为新增研究实现。
