"""未来预测模块预留位置。目前没有类、函数或可调用的预测接口。

现有路径由 encoder.py 编码观测历史，latent_formation.py 形成决策时刻的
StructuredLatent，再由 PhysicsCompiler 生成初始动态状态和固定条件。
latent_physics.advance 用于历史观测间的运动外推。这里尚未实现候选动作下的未来推演。
"""
