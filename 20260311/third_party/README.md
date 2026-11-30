# 第三方源码

packingsolver-0.1.1397 为官方PyPI发布源码包的逐文件副本，包含rectangle默认组合求解器及其公共模块。上游作者 Florian Fontan，许可证 MIT，完整原文保留在源码目录/LICENSE。目录内源码未修改。来源、发布包SHA256和331个文件指纹见 packingsolver-0.1.1397.provenance.json。

上游仓库 https://github.com/fontanf/packingsolver

官方发布包 https://pypi.org/project/packingsolver/0.1.1397/

构建时会按 extern/CMakeLists.txt 的固定版本拉取第三方依赖。平台编译产物、虚拟环境和客户数据保存在仓库外。

新增研究代码位于 research/，直接默认组合入口及源码核验见 research/default_packingsolver_20261130/。主项目测试不递归收集此目录中需要独立外部环境的上游测试，专门的C++入口/几何检查通过CTest执行。
