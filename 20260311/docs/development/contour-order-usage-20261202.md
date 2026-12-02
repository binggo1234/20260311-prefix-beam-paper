# 实验性轮廓完整订单驱动

新增 `inrp.contour_order.solve`，将独立单板轮廓接口串联为逐板订单候选。默认生产入口未切换。当前不包含自动前缀策略或上一轮建议的无支撑坐标优化。

```python
from inrp.budget import TotalBudget
from inrp.independent_constructor import ConstructiveInstance, Item, verify
from inrp.contour_order import solve

instance = ConstructiveInstance(
    244000, 122000, (Item('A', 'source-A', 50000, 30000),),
    trim=500, tool=600,
)
budget = TotalBudget(60, 6)
result = solve(instance, budget, request_scope='unique-order-version')
verify(instance, result)
```

输入整数单位0.01mm，维持独立构造器的名义尺寸和source身份契约。每单采用相同的短边、面积、长边三种初解排序规则，对相同序列去重后执行完整构造，保留最少板初解。单板接口接收剩余零件，按原包络面积1.1次幂收益、guide5及q1→128搜索；板间按原输入顺序删除已排身份，不进行前缀选择、跨板交换、收益修正或列生成。

逐板时间分配为 `min(board_seconds, remaining_search_time / remaining_envelope_area_lower_bound)`，默认每板最多3秒。X使用本板剩余时间的一半，Y使用其后剩余部分；所有子切片受同一父搜索截止时间约束，不重置整单预算。这个分配是本轮新增驱动的实验政策，尚未被单独证明有效。收尾预留由调用方的TotalBudget提供。

最终只返回齐套且核验通过的 `ConstructiveResult`。轮廓候选完整且严格少板时替换初解；未齐套、超时或平局时仍可返回完整初解。输入错误和连第一份完整初解都无法建立时抛错，不能将部分搜索伪装成完整结果。

关键元数据：

- `initial_boards`、`initial_completed`、`initial_layout_sha256`：完整初解及对照指纹。
- `contour_complete`、`contour_candidate_boards`：轮廓逐板候选是否齐套及其板数；未齐套板数为None。
- `contour_items_packed`、`contour_boards_completed`：搜索已完成部分，不是最终完整方案的需求数量或板数。
- `best_source`：`initial`或`contour`，区分最终结果来源。
- `board_search`：每张已完成板的配额、各方向搜索元数据及排入件数；单板束搜索可因切片中断，但已返回的合法子集仍可构成完整逐板候选。
- `contour_failed_board`：未能取得合法非空状态的终止板尝试，不计入完成板数。
- `contour_candidate_placements`：齐套轮廓候选的完整证书，保留平局或较差的候选，供单独审计；未齐套为None。实际订单字段只应保存在私有产物，不直接公开。

全局 `request_scope` 必须显式指定，驱动为每张板创建包含板号的单板作用域。最终名义坐标从内板刀具包络加回修边和半刀径，验证按源尺寸、允许旋转和刀具包络进行。

本驱动用于[27单全批验证](contour-full-cohort-20261202.md)。同总时间上限不代表相同实际评价次数；这是端到端组合验证，不是前缀消融或单一guide机制的因果检验。
