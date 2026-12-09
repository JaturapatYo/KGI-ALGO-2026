from abc import ABC, abstractmethod


class BaseStrategy(ABC):
    """Base interface for offline bar-driven portfolio simulation strategies."""

    def __init__(self, owner, strategy_name, handler, timeframe):
        self.owner = owner
        self.strategy_name = strategy_name
        self.handler = handler
        self.timeframe = timeframe

    @abstractmethod
    def on_data(self, bar):
        """Process a single OHLCV bar update during offline simulation."""
        raise NotImplementedError
