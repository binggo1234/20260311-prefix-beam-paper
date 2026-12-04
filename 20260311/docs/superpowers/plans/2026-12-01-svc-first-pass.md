# 原生首轮SVC隔离检查 Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans in this session. No delegation.

**Goal:** 检查原生单板能力支持的首轮SVC，能否从空布局独立保持F15的82张可行结果。

**Architecture:** 扩展既有default_rectangle CLI，增加可选SVC1模式。只配置公开OptimizeParameters，不复制或改动算法源码。整单只开SVC、限制一轮，保留预处理、单板自动求解与原生适用后处理。

**Tech Stack:** C++14、PackingSolver 0.1.1397、HiGHS、Python标准库、既有CMake/CTest。

**Spec:** 用户同意的本轮算法分析结论。F15完整624件，5mm修边、6mm刀径、不考虑纹理，沿用冻结输入。

## Global Constraints

- 旧三参数调用保持默认组合模式。新调用为instance.json new_prefix seconds SVC1。
- 整单NotAnytimeDeterministic模式，use_sequential_value_correction=true，not_anytime_sequential_value_correction_number_of_iterations=1。单板搜索配置沿用原生默认。
- 不添加前缀、不引入初解兜底、不新增启发式、不覆盖用户第三方文件改动。
- F15固定60秒上限、6秒收尾。固定一次运行，不调参数或重复挽救。
- 公开仅匿名计量，尺寸/坐标/身份映射留QA。只提交本轮文件，不提交用户许可证删除或元数据修改。

## Review Focus

- 模式未知应拒绝，不允许默默回落默认组合。
- 输入限单规格BinPacking，无缺陷/卸货约束。
- 已有输出应拒绝覆盖。
- 旋转和重复板型COPIES按源需求独立核验。
- 不完整输出保留状态，不计作通过或继承历史82张。

## Task 1: 可测试的SVC1入口

- [x] 增加check_svc_first_pass.py，复用几何检查器，覆盖旋转、重复需求、完整单板组合、非法模式/输入和覆盖保护。
- [x] 在旧二进制运行，确认因缺少新CLI而失败。
- [x] 最小扩展default_rectangle.cpp，输出模式与实际参数，新增独立CTest。
- [x] 编译并运行新增检查和全部既有原生CTest。

## Task 2: 固定工厂检查与归档

- [x] 求解前冻结协议、输入与二进制指纹。F15 SVC1仅运行一次。
- [x] 核验全部源类型需求、旋转、边界、非重叠、重复模板份数和净利用率。
- [x] 运行主仓库测试，检查用户改动保持原样，记录结果及未解决的因果归因。
- [x] 更新调用说明和匿名结果，提交/推送仅本轮改动。

## 执行记录

新增检查先在旧二进制失败，错误为旧CLI不接受SVC1。编译时核对并修正UnloadingConstraint的rectangle命名空间。随后三个新合成运行及六个原生CTest目标通过，主仓库549通过、3项既有跳过。

F15固定一次冷启动，首轮上报82张约22.148秒，工人约33.772秒，完整624件核验通过。保留原生逐板余料后处理，最终坐标不宣称等同于首次上报时的坐标；本轮只确认整单板数能力，尚未得到81张。

本轮只提交自有入口、检查和结果文件。用户修改的第三方元数据、许可证删除及备份目录不覆盖、不提交。提交/推送结果另存本地QA验证收据。
