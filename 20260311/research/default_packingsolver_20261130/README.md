# 引入项目的默认矩形组合求解器

官方PackingSolver 0.1.1397完整发布源码位于 ../../third_party/packingsolver-0.1.1397/。此入口直接调用 rectangle::optimize，保留默认自动算法选择，按官方Python绑定使用HiGHS线性规划后端，并设置预算、日志级别和被动结果记录。它支持上游矩形实例JSON，并输出完整CSV证书、结果JSON和改善轨迹。原生树搜索、序贯价值修正、列生成、下界与预处理均来自上游。

## 构建

需要CMake 3.28+及C++编译器。当前统一构建目录也包含前缀会话入口，源码路径默认指向仓库内固定版本。

```sh
cmake -S research/native_prefix_session_20261130 -B /tmp/prefix-default-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/prefix-default-build --target default_rectangle prefix_session prefix_svc prefix_pricing -j 4
ctest --test-dir /tmp/prefix-default-build --output-on-failure
python research/default_packingsolver_20261130/verify_vendor.py
```

上游固定依赖首次构建时联网获取。

## 调用

```sh
/tmp/prefix-default-build/default_rectangle instance.json new_output_prefix 60
```

instance.json使用上游格式，包含objective、bin_types和item_types。工厂数据需沿用已验证适配器，先转换为修边后内板和刀具包络整数尺寸。此可执行文件不自行猜测工厂CSV的字段含义。

输出为 new_output_prefix.csv、new_output_prefix.json、new_output_prefix.events.json。已有输出会被拒绝。60秒总预算内预留6秒用于收尾，计时从读取输入之前开始。事件记录每次上游报告的解的板数、完整性、算法标签和时间。部分预处理生成的解可能没有标签，原样保留空字符串。标签是本次运行记录，不能据此回改历史未记录轨迹的归因。是否完整可行由full、feasible判断，再以独立几何检查作为最终验收。

check_default.py执行两组旋转/副本/完整几何、事件字段和既有文件保护检查。完整工厂证书及身份映射保存在本地QA，公开仅含匿名结果。客户原始数据未进入第三方源码目录。

## 现有受限前缀入口

prefix_solver.py 使用现有 PackingRequest、初解、前缀解码器和 sequence_reference 的候选流，调用上述仓库内默认组合后端。保留空前缀 DIRECT、既有访问排序 SINGLE 和原字典序两件流 PAIR。前缀深度最多2，默认一次补全，调用者可以显式指定评价次数。每次从同一初始空状态生成前缀，固定其实际占用，补全所有余件并合并核验。这个入口使用候选枚举与最优保留，完整PUCT尚未接入。

```sh
PYTHONPATH=src python -m research.default_packingsolver_20261130.prefix_solver \
    request.json new_output_directory \
    --binary /tmp/prefix-default-build/default_rectangle \
    --mode PAIR --evaluations 1 --seconds 60
```

request.json 对应 inrp.handoff.PackingRequest 的 dataclass 字段，parts 每项含 part_id、source_part_id、nominal_width_mm、nominal_height_mm、allowed_rotations_deg。此工厂接口要求允许0/90旋转，几何可精确表示为0.01mm。主项目依赖需已安装。输出目录必须是新目录，其父目录需存在。

Python调用可以传入自定义前缀序列，UID对应request.parts从1开始的顺序。

```python
from research.default_packingsolver_20261130.prefix_solver import run

result = run(request, binary_path, new_output_directory,
             mode="PAIR", max_evaluations=1, total_s=60,
             prefixes=[(uid_a, uid_b)])
```

相同总预算涵盖两次公共初解、候选生成、子求解、保存和几何核验。CLI计时在读取请求与重型导入前开始；Python调用从run入口计时，也可通过started_at将调用者的输入准备计入。子求解失败、超时或证书无效会记录，并保留已验证完整解。某个前缀覆盖全部订单时直接验证固定布局，无需再调用后端。初解本身在搜索预算内无法完成时会抛出BudgetExpired。

result.json包含best_source、best_prefix、best_boards、best_placements和产品净利用率。每次评价保存输入JSON、原始证书、事件、日志及合并结果。best_source可区分初解兜底与前缀补全。best_placements中的x/y/w/h以0.01mm为单位，坐标相对修边后内板，尺寸为刀具包络。还原名义零件左下角时，x_mm=x/100+trim_mm+tool_diameter_mm/2，y同理；名义宽高从源零件及朝向还原。

固定占用通过defects传入，k张已有板成本1，新板成本k+1，确保少开新板优先；始终将所有前缀板计入物理板数。该转换会形成VariableSizedBinPacking实例，默认自动调度可能随板型改变。相同新增板数下的成本次级项偏好少使用已有板的剩余空间，需要在研究对照中保留该说明。

[F15集成检查与预算限制](../../docs/development/default-prefix-integration-20261201.md)。单次单件、双件前缀均核验为82张；将60秒分为两次补全时，两组均未完成余件，结果完整保留。默认一次补全是本版的工程配置，尚无前缀额外省板或搜索效率增量结论。

## 隔离首轮SVC

```sh
/tmp/prefix-default-build/default_rectangle instance.json new_output_prefix 60 SVC1
```

SVC1是新增的受控调用模式，仅支持单规格BinPacking且无缺陷/卸货约束。整单层只启用原生SVC，使用NotAnytimeDeterministic模式并限制一次外层迭代。单板调用继续使用原生optimize自动选择，保留普通树搜索队列上限128、最大空闲空间搜索队列上限16，以及原生引导规则和方向选择；没有新增前缀或每板展开上限。原生预处理与下界计算保留，因此该模式不是剥离所有辅助模块后的最小源码实现。

从空布局求解，不接收初始证书，未完成时按full/feasible原样记录，不继承历史布局。新增输出whole_order_mode、svc_iterations_limit和两个单板队列上限。旧三参数CLI继续使用DEFAULT模式，也可显式传DEFAULT。未知模式拒绝，已有输出保护沿用原入口。

check_svc_first_pass.py包含三个合成运行，核验原生SVC路径、旋转、重复需求、完整几何及非法模式/输入和覆盖保护。原有默认入口与前缀集成检查继续执行。

原生预处理与适用的逐板余料后处理均保留。SVC1的整单构造只有一轮，后处理仍可能改动板内坐标而不减少板数。首次上报完整解和整个工人结束时间分别记录。[F15首轮能力检查](../../docs/development/svc-first-pass-core-20261201.md)。
