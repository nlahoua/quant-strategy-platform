"""QSP core library.

Shared by every service and module of the Quant Strategy Platform:

* ``contract``   – module manifest, provenance envelope, capability schemas (Module Contract v1.1)
* ``arrowio``    – Arrow IPC transport with envelope metadata
* ``bitemporal`` – point-in-time views with a hard look-ahead barrier
* ``stats``      – performance metrics, PSR / Deflated Sharpe, LTTB downsampling
* ``engine``     – vectorised backtester (signal at close t, execution at t+1)
* ``sim``        – stylised market simulator and null models for calibration
* ``runtime``    – module SDK: registration, heartbeats, draining, causal data client
"""

__version__ = "0.1.0"
