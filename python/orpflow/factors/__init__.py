"""The factor study: daily data of every contract, signals, portfolios, costs and the evaluation.

Where to begin:

1. ``panel`` and ``market``: the data, one row per contract and day, and what is known when.
2. ``signals``, ``learned``, ``trend``, ``basis``: from data to a view of each contract.
3. ``portfolio``, ``costs``, ``simulate``: from a view to positions, prices and results.
4. ``strategies`` and ``suite``: how each strategy is put together, and the run on one split.
5. ``trials``, ``confidence``, ``evidence``, ``bias``, ``allocate``: is it luck?
6. ``decide``, ``books``, ``bybit``: the forward test, real trading costs, another exchange.

``docs/architecture.md`` describes each step.
"""
