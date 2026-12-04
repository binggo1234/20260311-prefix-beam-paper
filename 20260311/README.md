# Project Layout

This directory is the actual project root used by the solver and experiment scripts.

## Main folders

- `src/inrp/`
  - core algorithm package
- `data/`
  - industrial and public benchmark inputs
- `tests/`
  - regression and unit tests
- `outputs/`
  - experiment outputs
- `experiments/`
  - small helper experiment scripts

## Core files

- `src/inrp/contour_order.py`
  - opt-in experimental full-order contour driver with complete-incumbent fallback; [API](docs/development/contour-order-usage-20261202.md), [all27 results](docs/development/contour-full-cohort-20261202.md)
- `src/inrp/contour_constructor.py`
  - independent single-board contour prototype with scoped resumable geometry; [API and measured gaps](docs/development/contour-state-resume-20261202.md)
- `src/inrp/independent_constructor.py`
  - independent integer MaxRects and single-board beam constructor; see [CLI/API](docs/development/independent-constructor-usage-20261201.md)
- `src/inrp/mcts.py`
  - main implementation of `rh_mcts_ref`, `rh_mcts_beam`, `rh_mcts_prefix_beam`, and the opt-in `rh_mcts_prefix_beam_complement`
- `src/inrp/runner.py`
  - variant registry and run orchestration
- `src/inrp/cfg.py`
  - shared configuration
- `run_benchmark_suite.py`
  - suite-based benchmark runner
- `run_paper_experiments.py`
  - paper table generation entry point

## Output policy

- Final paper results live in `outputs/paper_final/`
- Older exploratory outputs live in `outputs/archive_exploration/`

## Development notes

- [2026-12-04 standalone typed contour](docs/development/standalone-typed-contour-20261204.md): project-owned standard-C++ search completes F15 in82 boards without PackingSolver/TreeSearchSolver runtime; old contour85. Established mechanisms are attributed; no prefix novelty claim.

- [2026-12-04 attributed native single-board bridge](docs/development/native-board-bridge-20261204.md): project order/inventory driver plus PackingSolver board backend reproduces F15 82 from empty; independent contour remains85. Native dependency is explicit; no prefix or original-method gain claimed.

- [2026-12-04 supported candidate traversal](docs/development/contour-supported-candidates-20261204.md): fixed-work action/state parity and reduced candidate cost; paired full F15 remains 85 boards, with no material saving.

- [闭合补全与基础优先全批验证，2026-12-02](docs/development/contour-closure-budget-20261202.md)。原32见证均完成补全，本次4638候选封板检查0追加遗漏，基础齐套16/27；对TYPE仍0胜14平13负、5374对5346张，材料验收未通过。多件订单宽趟未齐套，未采用宽候选；667项通过/3跳过，收益/候选/前缀保持。
- [PackingSolver固定源码与自有代码差距，2026-12-02](docs/development/packingsolver-code-gap-map-20261202.md)。明确Knapsack子集接口没有普遍补满保证、SSK单趟1.0与SVC多轮1.1不同、全局timer/类型库存/模式与收益反馈的层次。优先修自有封板与预算，再等价加速，外层模式/收益修正和列生成后置；本轮无算法改动或新实验。
- [全27单失效原因审计，2026-12-02](docs/development/contour-failure-audit-20261202.md)。32/828张齐套轮廓候选板仍可合法追加，同检查TYPE为0/825；24张追加板各方向q1均已完成，指向最终选中状态的封板契约。17单未齐套中16单保持已封板时已必然落后TYPE；另证实高收益/低面积模式偏好。本轮只审计，不改算法、不重跑矩阵。
- [完整27单轮廓/TYPE对照，2026-12-02](docs/development/contour-full-cohort-20261202.md)。54次最终方案均核验；轮廓2胜11平14负、5381对5346张，汇总净利用率90.1902%对90.7807%。轮廓候选仅10/27齐套，其余采用初解；不提升为主方法。新增逐板驱动及9项检查，全仓658通过/3跳过，原构造与前缀未改。
- [固定两例的遍历热点与见证存活，2026-12-02](docs/development/contour-traversal-survival-20261202.md)。两例X/Y均有见证路径通过宽128队列保留至完整深度；固定浅层约67.76%/59.27%坐标对必然无支撑。完成层诊断自然找到同收益见证，不替代原3秒结果；本轮仅诊断，算法和前缀未改。649项通过、3项跳过。
- [固定两处差距：候选覆盖与成本优化，2026-12-02](docs/development/contour-cost-coverage-20261202.md)。两份见证均可几何重放；24,717个子状态等价，固定浅层工作约2.83–2.98倍加速。同3秒早期收益比98.38%→99.85%，中段94.87%不变；均未达到参照，无整单省板或新前缀策略。649项通过、3项跳过。
- [独立单板状态恢复接口，2026-12-02](docs/development/contour-state-resume-20261202.md)。默认无自动前缀选择，显式订单scope与共同预算，26项新检查通过；早/中重放收益98.38%/94.87%，尾部19件达到参照。尚未提供完整订单82张能力，原完整构造未改。
- [SVC单板入口约简消融与独立实现范围，2026-12-02](docs/development/svc-inner-reduction-20261202.md)。固定外层off＋guide5，单板入口约简on/off两组均完整82张；关闭组82张采用标签全部为轮廓guide5。独立底座范围明确为轮廓状态、收益目标/队列及首轮逐板补全，暂缓复杂约简；现有独立核心未改。
- [外层off＋仅guide5联合兼容，2026-12-02](docs/development/svc-joint-compatibility-20261202.md)。F15单次冷启动仍完整82张、净利用率93.901%，首次完整约8.462秒；原始几何、逐板参数及映射核验通过。单板内部约简/辅助搜索仍保留，没有新81张或独立核心增益。
- [分开控制外层约简与单板guide，2026-12-01](docs/development/svc-native-ablation-20261201.md)。F15原组合82张、仅关闭外层约简82张、仅guide4为83张、仅guide5为82张；四份源几何及实验组元数据核验通过。没有新81张，联合关闭外层＋仅guide5尚未测试，独立核心未改。
- [首轮SVC逐板来源追溯，2026-12-01](docs/development/svc-board-trace-20261201.md)。F15记录开关均保持82张，且与旧证书完全一致；81张主轮廓、1张最大空闲空间，guide5/4分别57/24张。内部预处理改变29型尺寸、107型方向标记；来源频数不作机制增益归因。
- [几何排序与预截断分开检验，2026-12-01](docs/development/independent-geometry-order-20261201.md)。TYPE候选固定，原排序84/95张，largest_free排序及后移截断均84/96张，无新增省板；额外评价成本与全部负结果保留。
- [独立核心搜索预算交互，2026-12-01](docs/development/independent-search-budget-20261201.md)。束宽8/32与节点256/1024共8次执行，宽32需配套预算才能恢复完整候选，仍未优于F15的84张/F24的95张，不构成极限证明。
- [冻结类型覆盖规则验证F24，2026-12-01](docs/development/independent-type-coverage-f24-20261201.md)。不改实现，F24从96张降至95张；与F15合计182→179张，仍比已知强参照175张多4张，尚无全27单结论。
- [独立核心类型覆盖对照，2026-12-01](docs/development/independent-type-coverage-20261201.md)。同输入、同初解和预算上限，F15类型优先84张、面积优先86张，完整省2张；单订单结果，仍高于已知82张。
- [独立矩形构造核心，2026-12-01](docs/development/independent-constructor-20261201.md)。不依赖原生排样库运行，F15完整624件86张，束搜索相对自身初解未省板，尚未保持已知82张能力。
- [单板SVC前缀原型与来源说明，2026-12-01](docs/development/single-board-prefix-svc-20261201.md)。前缀进入单板组合生成，F15同后端三组均84张，尚无板数增量，原算法来源保留。
- [默认组合求解器接入现有前缀，2026-12-01](docs/development/default-prefix-integration-20261201.md)。新增可运行入口，单次单件/双件前缀均通过F15完整82张核验；两次分摊预算未完成的结果保留。
- [默认组合求解器完整源码引入，2026-11-30](docs/development/default-packingsolver-import-20261130.md)。官方0.1.1397版331文件已入库，默认组合入口通过F15完整82张核验，本次最终标签为SVC it 0。
- [原生共享前缀会话，2026-11-30](docs/development/native-prefix-session-results-20261130.md)。C++常驻接口与Python调用已实现，19项原生检查通过；F15逐候选冷/共享证书一致，尚无整单节材或可靠加速证据。
- [前缀接入 PackingSolver 的F15三组试验，2026-11-30](docs/development/factory-prefix-packingsolver-results-20261130.md)。空前缀、短边前缀和SINGLE访问排序候选均为82张，接口可用，未观察到额外省板。
- [F15 最空五板的 34 件，2026-11-30](docs/development/factory-f15-five-to-four-20261130.md)。四板可行性未决，完整五板解拼回为 85 张。
- [四件组合嵌入工厂整单的对照，2026-11-30](docs/development/factory-group-embedding-20261130.md)。在相同前两件之后调整余件，连排并采用局部成功顺序时，F15 为 85 张，F24 为 96 张，两组均在第二件分板。另将组合单独封存并重排余件，整单仍分别用 85、96 张。
- [两个四件组合的完整能力表，2026-11-30](docs/development/factory-local-capability-results-20261130.md)：两固定目标各24排列完整、共50次完整调用；初解均2张，K1/K2/全24最低均1张。两个组合不支持“顺序无法弥补的局部落位缺口”，不换目标挽救；只说明局部排序可解，未达到整单82/93、没有K2最低板数增量或新创新。停止这次小探针，问题回到全订单分组/补全，默认代码及前缀限制未改。
- [82／93张见证的结构对照，2026-11-29](docs/development/factory-witness-structure-results-20261129.md)：0次新排样；在最有利板号配对与同形副本对应下，两对保存布局分别至少402/624件、532/739件改变板组，朝向边际变化156/203件。仅是特定布局间差异，不证明K2不可达或落位瓶颈。独立整数指派与几何复核通过，固定两个四件单板目标及24排列能力协议；该探针和消融均尚未实施，默认代码、主稿及前缀上限未改。
- [外部布局潜力探针，2026-11-29](docs/development/factory-external-potential-results-20261129.md)：固定4单、各60秒总上限，PackingSolver0.1.1397在624件得到82张（旧85）、739件93张（旧95），净利用率93.9014%/93.2249%，两份布局独立复核通过；2819/2416件未返回完整解，0板不计收益。外部见证只证明布局机会，不是本项目创新、当前K2可达或全27单80%验证。下一步分析具体组合/落位差异，暂停新增评分和扩大矩阵；默认代码及主稿未改。
- [强基序随机两件全批对照，2026-11-29](docs/development/factory-strong-pair-results-20261129.md)：54次运行全部有效；相对当前强单件2胜22平3负（7.4074%），5363对5362张，净多1张、汇总净利用率下降0.016877个百分点。两处胜例均为已有工厂板数，未达到22/27且全批净省板门槛；停止推进本冻结配置，不调参挽救。部分等评价公共子集早期收益另列，不替代全批终值；默认算法和主稿未改，受限前缀主题保持。
- [80%严格省板目标与当前方法处置，2026-11-27](docs/development/factory-win-target-decision-20261127.md)：当前3/27仅11.1%，24个平局订单的候选规则不变；基序修正固定为强基线，不作为多数订单有效的主方法。用户希望至少80%严格省板，后续按完整27单至少22胜、相同强基线/约束/预算探索，同时保留全批材料指标；目标尚未证实可达，没有新增排样或调参。
- [全27个工厂任务基序对照，2026-11-27](docs/development/factory-anchor-cohort-results-20261127.md)：54次运行全部有效；同30秒/626次启动上限，固定已选初解基序5362张、原短边5365张，3胜24平0负，净利用率增加0.050611个百分点。仅F04/F15/F18实际改变基序，各省1张；实际评价数不同，等评价检查点按公共覆盖单列。4678条布局核验、独立复审、2139份文件保护通过；归档协议、54行运行和27行汇总。默认算法和主稿未改，无新84张布局或新选择器创新。
- [工厂85张尾板与84张容量核查，2026-11-27](docs/development/factory-tail-capacity-results-20261127.md)：同624件订单，整单90.5872%，去尾1/3/5张后为90.8703%/91.0435%/91.1553%，对应被排除零件面积另列。84张需整单91.6656%，工具包络面积条件未排除，但未找到84张布局；当前完整Greedy-K1最低85张。仅核查已有布局和指标，无新排样、无新增启发式；不以去尾统计替代全订单省板。
- [工厂624件Greedy基序对照，2026-11-27](docs/development/factory-greedy-anchor-results-20261127.md)：全部624个单件前缀覆盖，固定已选Greedy补全最低85张，短边补全最低86张；7个UID前缀达85张，首次第45次新评价、约6.622秒。相同任务净利用率增加1.05334个百分点，达到已有ASH85张而非新纪录。626份布局核验、独立复审和仓库496项检查通过、3项既有可选集成跳过；归档组合函数及测试。后续全27任务对照已完成（见上方新报告），默认算法和主稿未改。
- [工厂订单优先及完整单件诊断，2026-11-27](docs/development/factory-priority-results-20261127.md)：回到用户27份工厂任务，重核39267件及81行旧指标。624件订单的完整短边K1族最低86张，固定随机623个两件也最低86张，已知ASH85张仍有效；新定位ASH围绕Greedy86张扰动，而现有前缀补全基序是短边87张。后续Greedy基序对照已达到85张，见上方新报告；本条保留原两项诊断结论，默认算法和主稿未改。
- [省板机会证书核查，2026-11-26](docs/development/opportunity-certificates-20261126.md)：原90次运行的10个配置中，保存最好布局有4个可证明全局最优，6个最优值仍在区间内；CLASS09利用率67.275%已最优。10配置仅7种零件多重集，已补充样本限制，不改反馈负结论；无新排样或工厂收益。后续标准三板参照返回UNKNOWN；现已回到工厂订单主线。
- [跨公开实例反馈验证，2026-11-26](docs/development/public-feedback-validation-results-20261126.md)：10个未参与机制选择的CLASS第02实例、90次冻结运行全部有效。重合反馈与直接随机各689张，同窗口哈希688张；对直接随机1胜28平1负，匹配成功覆盖的两例评价成本都更高，关闭当前版本增益主张。归档冻结策略/测试，12245份布局与独立复审通过，仓库476通过、3个既有可选集成跳过；无工厂新结果，默认算法和主稿未改。
- [有界联合反馈：启动通过、效果未通过，2026-11-26](docs/development/bounded-joint-feedback-results-20261126.md)：交错版本2次单件探测后即开始两件搜索；重合组9/未达256/240次，直接随机131/31/31次。停止本版FIFO16/r2的主方法推进，不调参挽救；22项检查、1305份布局审计及独立复审通过。无工厂新结果、默认算法和主稿未改。
- [缺件类型重合：单例机制预试验，2026-11-26](docs/development/joint-failure-overlap-pilot-20261126.md)：计入100条单件探测后，三个冻结次序在166/191/149次总评价到达已知27张；同256次上限直接随机1/3到达、面积评分0/3、顺序扫描0/1。12项私有检查、2258份布局及独立只读复审通过；这是暴露公开单例的效率信号，尚非创新成立、最好板数刷新或工厂增益，默认算法和主稿未改。
- [创新边界与目标反馈小诊断，2026-11-26](docs/development/innovation-scope-feedback-diagnostic-20261126.md)：CLASS07的100个单件目标容量扫描中，已知联合成员7排48–55、87与47件并列第一；单件缺件面积不能清楚提示该组合。停止直接按此评分截取首件的方案，已有思想保留参照；8项私有检查和104份布局只读审计通过，生产代码/工厂数据/主稿未改，无省板新发现或创新成立结论。
- [定向文献与机制决策，2026-11-26](docs/development/mechanism-literature-decision-20261126.md)：核对GDRR、GeoNest及神经启发式参数搜索等方法和两个作者仓库。优先研究目标板数下的未放件反馈，明确与已停用剪枝/阻塞规则的区别、评价接口变化和停止条件；尚非新创新，无代码改动或新增利用率结果。
- [工厂尺寸角色核查，2026-11-26](docs/development/factory-input-dimension-contract-20261126.md)：原81次实验保留为Fleng/Fwidth名义模型对照。9份可解析XML的17147件轴对齐矩形，其CutLength/CutWidth均对应RawLength/RawWidth，仅1403件也对应Fleng/Fwidth。需显式区分尺寸角色及边界语义，不能自动声称实际下料制造验证；5/6毫米值、默认算法及主稿未改，未产生新算法或省板成果。
- [全部27个工厂任务直接对照，2026-11-26](docs/development/factory-ash-reference-results-20261126.md)：81次30秒运行及10068份布局记录核验通过。共同初解5381张，单件5365、两件5363、ASH5364；两件相对强单件净少2张、整体净利用率增加0.033735个百分点。ASH仅单种子，无稳定优势或新创新结论；2416件本轮未覆盖旧371张序列，旧见证复核仍有效。
- [同解码器ASH序列策略直接对照，2026-11-26](docs/development/ash-prefix-reference-results-20261126.md)：30次冻结运行全部有效；1000评价组CLASS07的PAIR和ASH三种子均27张，5秒组均28张；CLASS04中ASH第1–2次新评价省板，单件扫描第29次。466项回归通过、4项私有计时回归通过；无新工厂结果，不成立前缀独有评价效率或新创新。
- [余件—旧板面积流检验，2026-11-26](docs/development/residual-area-flow-probe-20261126.md)：12个保存状态诊断；五个两件状态的下界全部23.5954，未通过预定早期区分检验，停止该评分。9项原型测试及独立四割验证通过，无新工业搜索或材料收益；下一步仅补齐同解码器ASH序列策略参照，尚未实施。
- [CLASS07前缀联合效应，2026-11-26](docs/development/class07-prefix-interaction-20261126.md)：五条给定序列冷重放，两个单件均28张、正反两件前缀均27张；新定位同面积余料对69×15零件接纳能力的差异。用于研究联合选择及余件—余料适配，尚非新方法、工业增益或泛化证据。
- [目标板数可行性机制核查，2026-11-26](docs/development/target-feasibility-probe-20261126.md)：普通剩余面积界不区分前缀；181条保存序列的封闭板界相对开板上限额外提前量为0，停止该候选。11项原型检查、440项生产回归通过；无工厂新搜索、无新增利用率结果。
- [完整几何序列去重，2026-11-26](docs/development/exact-geometry-dedup-20261126.md)：默认关闭的精确候选去重；440项测试通过，三组开发配对有效。固定工作量178件流水线耗时约降49.89%、2416件约降6.83%；同30秒不同几何覆盖12→13，双方仍371张，无新增材料收益。用户转达的工厂口径已确认：不考虑纹理、修边5毫米、刀径6毫米，与现有实验设置一致；此前纹理和修边缺口判断已撤回。
- [三篇近邻的机制筛选，2026-11-18](docs/development/near-neighbor-mechanism-20261118.md)：取得FAEO作者接收稿并核对续算机制；不同单件前置候选的共同序列开头为零，不直接移植其存档查找。Pilot与2026预见剪枝仍缺完整方法正文；无新排样实验。
- [跨行业排样文献研判，2026-11-17](docs/development/cross-industry-literature-20261117.md)：扩展至玻璃、船舶钣金、服装皮革、物流及芯片/PCB；16项分层条目、12个DOI核对、7个仓库快照。区分目标可行性、评价精度、布局修正和几何学习；本轮不编码新机制、不运行排样。
- [受限前缀章节取舍与证据边界，2026-11-17](docs/development/restricted-prefix-chapter-disposition-20261117.md)：固定强初解＋简单扫描，停止当前复杂路线追加；本地形成章稿及创新证据表，分开报告材料潜力、预算效率和工程优化。独立算法创新及新工业订单有效性尚未成立；默认求解器未改。
- [K2生命周期修复及同预算复核，2026-11-17](docs/development/k2-lifecycle-repair-20261117.md)：消除记录钩子的引用环；含CLASS05单列中断补做，原5例均在120秒内正常退出，旧记录保留。CLASS03完整9900候选无省板见证，其余4例时间删失；72项相关测试通过。
- [K=2表达增量诊断，2026-11-16](docs/development/k2-reachability-20261116.md)：CLASS07由完整K=1的28张降为27张，1例有效正例；5例退出失败，不作阴性结论。47,036份保存布局审计通过；修正跨进程绝对时钟误比，原记录保留。
- [完整K=1可达性诊断，2026-11-16](docs/development/k1-reachability-20261116.md)：7例各100候选全覆盖，693次新序列重放、714份布局审计；CLASS04在第29次评价从4张降至可证明最优的3张，其余6例无单件省板见证。未新增启发式。
- [外部CLASS算例筛查，2026-11-15](docs/development/external-sequence-screen-20261115.md)：10个项目新公开实例、30次有效运行、450份布局审计；简单前缀相对每例最强参照0胜10平0负，未通过预定继续筛查门槛。现有27份工业任务均已历史暴露，不能再称未见集。
- [同解码器序列邻域实测结果，2026-11-15](docs/development/sequence-neighborhood-results-20261115.md)：已知739件订单、每臂12次新序列评价，简单单件前缀95张，一般插入及Kendall穷举访问均96张；45份布局审计通过。保留简单强基线，尚未证明创新或独立订单优势。
- [执行前冻结的序列邻域对照协议v1，2026-11-15](docs/development/sequence-neighborhood-protocol-20261115.md)：三个参照的候选顺序、统一去重及预算规则；执行状态见上述结果报告。
- [近邻方法差异审查，2026-11-14](docs/development/method-difference-audit-20261114.md)：取得2021非断头多板序列方法全文；受限前缀可精确嵌入BubbleSearch决策向量框架。现有表示不足以单独证明创新，生产代码继续冻结。
- [等12次完整评价的前缀策略对照，2026-11-13](docs/development/matched-prefix-budget-20261113.md)：739件已知订单上，当前搜索96张，简单短前缀扫描95张，后者第2次评价省板；统一强初解与入口状态，暂停继续投入当前复杂路线。不是前缀开关或PUCT消融。
- [身份安全的几何蓝图复用，2026-11-13](docs/development/blueprint-memo-20261113.md)：固定大订单重放耗时中位降幅约17.31%；同30 s配对完成候选12→15，双方均371张、净利用率89.877%，本次没有新增省料收益。
- [延迟构造与 2416 件 371 张见证，2026-11-13](docs/development/deferred-decoder-20261113.md)：同序列结果保持一致，固定工作量重放耗时中位降幅约12.35%，同30 s预算完成候选10→13并发现372→371张方案。
- [30 秒全订单单件前缀扫描，2026-11-13](docs/development/single-prefix-scan-20261113.md)：按需调用的扫描接口；三个已知订单配对一胜两平，178 件达到 28 张，并报告评价覆盖和收尾成本。
- [全订单单件前置诊断，2026-11-13](docs/development/single-prefix-landscape-20261113.md)：178 件订单遍历后找到 29→28 张见证，完成独立冷重放，并定位现有两 single 入口的覆盖缺口。
- [当前研究定位与创新证据门槛，2026-11-13](docs/development/restricted-prefix-contribution-20261113.md)：受限前缀的节材表达能力与预算效率；明确近邻文献、现有证据及尚未成立的贡献。
- [Restricted-prefix complement iteration, 2026-10-16](docs/development/prefix-complement-20261016.md): scope, budgeted usage, evidence fields, tests, and limitations. This development variant is not a replacement for frozen paper results.
- [Warmstart budget split, 2026-10-20](docs/development/warmstart-budget-20261020.md): preserve search time with a 20% / 5 s optional-initialization allowance while retaining exact Greedy.
- [Staged prefix completion, 2026-10-28](docs/development/staged-completion-20261028.md): opt-in single-mode screening and quota-controlled promotion, separate fidelity caches, paired development results and acceptance limits.
- [Type-fair expansion, 2026-10-30](docs/development/type-fair-expansion-20261030.md): isolated action-access policy and matched negative quality result; remains disabled, not adopted as a material-utilization improvement.
- [Complete saving witness advancement, 2026-11-11](docs/development/prefix-witness-20261111.md): default-off early prefix advancement; actual fresh deeper evaluation verified, but all final board counts tie the concurrent staged control, so no material-quality promotion.
