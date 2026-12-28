"""experiment: 実行統括（runner＝全実験ドライバ）・出力統括（results）・2D viz 駆動（batch_viz）・並列足場（execution）。

re-export は行わない（利用側は各サブモジュールを直接 import する）。エンティティ生成 factory は domain 層
（domain.factory）へ移設済み＝下位の sim.builder が experiment を import する逆流／潜在循環を解消した。
"""
