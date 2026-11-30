# 引入项目的默认矩形组合求解器

官方PackingSolver 0.1.1397完整发布源码位于 ../../third_party/packingsolver-0.1.1397/。此入口直接调用 rectangle::optimize，保留默认自动算法选择，按官方Python绑定使用HiGHS线性规划后端，并设置预算、日志级别和被动结果记录。它支持上游矩形实例JSON，并输出完整CSV证书、结果JSON和改善轨迹。原生树搜索、序贯价值修正、列生成、下界与预处理均来自上游。

## 构建

需要CMake 3.28+及C++编译器。当前统一构建目录也包含前缀会话入口，源码路径默认指向仓库内固定版本。

```sh
cmake -S research/native_prefix_session_20261130 -B /tmp/prefix-default-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/prefix-default-build --target default_rectangle prefix_session -j 4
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
