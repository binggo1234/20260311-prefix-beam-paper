# 独立矩形构造入口

从项目根执行，不需要安装原生排样库或编译C++。

```sh
PYTHONPATH=src python -m inrp.independent_constructor request.json new_result.json --seconds 60 --candidate-mode area
```

request.json沿用PackingRequest的名义尺寸字段，不需要导入handoff模块。

```json
{
  "case_id": "example",
  "board_width_mm": 2440,
  "board_height_mm": 1220,
  "trim_mm": 5,
  "tool_diameter_mm": 6,
  "allow_rotation": true,
  "geometry_semantics": "nominal_with_tool_clearance",
  "parts": [
    {
      "part_id": "A",
      "source_part_id": "source-A",
      "nominal_width_mm": 500,
      "nominal_height_mm": 300,
      "allowed_rotations_deg": [0, 90]
    }
  ]
}
```

只接受单一规格原板、无缺陷、无卸货约束。尺寸须有限且精确到0.01mm，part_id唯一。source_part_id是必须保留的源身份字段。全局旋转开关与逐件允许角度共同生效。输出路径已存在则拒绝覆盖。输入读取、完整构造、搜索、核验和输出使用同一预算，预留最多6秒且不超过总时限10%收尾。预算采用协作式检查，外部正式工人仍应设置进程超时。

输出含完整名义placements、full/feasible、boards、net_utilization_percent、elapsed_seconds和meta。输出名义坐标包含刀具半径偏移，板内边界和非重叠按刀具包络验证。meta区分初解数、初解板数、束搜索是否尝试/完成/中断、已完成部分的件数和节点展开；部分搜索不是完整候选。

Python接口也可直接使用整数模型，单位为0.01mm。

```python
from inrp.budget import TotalBudget
from inrp.independent_constructor import ConstructiveInstance, Item, solve, verify

instance = ConstructiveInstance(
    width=244000, height=122000, trim=500, tool=600,
    items=(Item("A", "source-A", width=50000, height=30000),),
)
budget = TotalBudget(total_s=60, closing_reserve_s=6)
result = solve(instance, budget, beam_width=8, branch_limit=8, node_limit=256)
verify(instance, result)
```

调用方可在读取原始输入前创建TotalBudget，随后将同一对象传入solve。新模块只依赖Python标准库和项目预算模块，不需要原有MCTS、前缀搜索、ORTools或第三方原生排样库才能运行。项目其他入口仍可能使用它们，本次没有修改项目整体依赖声明。

测试：`python -m pytest tests/test_independent_constructor.py -q`。该实现属于既有MaxRects/束搜索方法的独立实现，非已验证的新算法。[F15结果与限制](independent-constructor-20261201.md)

## 候选截取对照

CLI可指定`--candidate-mode area`或`--candidate-mode type`，Python接口使用`solve(instance, budget, candidate_mode="type")`。默认area保留原有按面积及短边匹配排序统一截取动作的行为。

type模式先为每个当前可放置类型选出原评分最佳动作，再按同一评分取最多branch_limit种代表。类型不足时用原排序中的其他合法动作补足，动作上限不变。类型按原始名义宽、高、允许旋转元组定义，不额外合并交换长宽的类型。该模式覆盖的是排名靠前的不同类型，不是从全订单类型中均匀抽样。

meta新增candidate_mode、initial_layout_sha256、beam_root_coverage、beam_candidate_boards和best_source。初解哈希用于确认对照初解一致；每板根覆盖只描述该空板阶段，不代表整棵搜索树覆盖率。beam_candidate_boards仅在整单候选完成时有值，因上界剪枝或超时未完成时为null。最终布局仍只在严格少板时替换初解。

## 几何状态排序和截断时机消融

```sh
# A: TYPE、原状态排序、提前截断
PYTHONPATH=src python -m inrp.independent_constructor request.json new_A.json --seconds 60 --candidate-mode type --state-order area --candidate-stage pre
# B: 只改队列几何排序
PYTHONPATH=src python -m inrp.independent_constructor request.json new_B.json --seconds 60 --candidate-mode type --state-order largest_free --candidate-stage pre
# C: 在B下只后移类型内部落位选择
PYTHONPATH=src python -m inrp.independent_constructor request.json new_C.json --seconds 60 --candidate-mode type --state-order largest_free --candidate-stage post
```

Python接口增加`state_order="area"|"largest_free"`与`candidate_stage="pre"|"post"`，默认均保留旧路径。post要求candidate_mode="type"。largest_free仅在已排面积相同时优先更大的单个空闲矩形，不把重叠空闲矩形面积相加；该指标仅用于排队，不替代最优解比较目标。

post沿用pre确定的类型与逐类名额，先对这些类型的其他合法落位构造子布局，再按当前队列键选择相同数量。新增meta.child_geometry_evaluations记录束搜索子布局构造次数，额外代价需与父状态展开数区分。超时仍保留完整初解。

[F15/F24结果](independent-geometry-order-20261201.md)未观察到新增省板，F24几何模式退化，因此B/C保留为实验选项，不推荐取代已验证的TYPE/area/pre参照。
