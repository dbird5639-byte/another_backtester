#!/usr/bin/env python3
"""
Backtesting Engines Package
Self-contained backtesting engines for local development
"""

# Import all engines
from .base_engine import BaseEngine, BaseEngineConfig
from .core_engine import CoreEngine, CoreEngineConfig
from .risk_engine import RiskEngine, RiskEngineConfig, RiskParameterSet
from .statistical_engine import StatisticalEngine, StatisticalEngineConfig
from .validation_engine import ValidationEngine, ValidationEngineConfig
from .epoch_engine import EpochEngine, EpochEngineConfig
from .alpha_decay_engine import AlphaDecayEngine, AlphaDecayEngineConfig

__all__ = [
    # Base engine
    'BaseEngine', 'BaseEngineConfig',
    
    # Core engines
    'CoreEngine', 'CoreEngineConfig',
    'RiskEngine', 'RiskEngineConfig', 'RiskParameterSet',
    'StatisticalEngine', 'StatisticalEngineConfig',
    'ValidationEngine', 'ValidationEngineConfig',
    'EpochEngine', 'EpochEngineConfig',
    'AlphaDecayEngine', 'AlphaDecayEngineConfig'
]

# Version information
__version__ = "1.0.0"
__author__ = "Backtesting Engine System"
__description__ = "Self-contained backtesting engines for local development"

# Engine registry for easy access
ENGINE_REGISTRY = {
    'core': (CoreEngine, CoreEngineConfig),
    'risk': (RiskEngine, RiskEngineConfig),
    'statistical': (StatisticalEngine, StatisticalEngineConfig),
    'validation': (ValidationEngine, ValidationEngineConfig),
    'epoch': (EpochEngine, EpochEngineConfig),
    'alpha_decay': (AlphaDecayEngine, AlphaDecayEngineConfig)
}

def get_engine(engine_name: str):
    """Get engine class by name"""
    if engine_name.lower() in ENGINE_REGISTRY:
        return ENGINE_REGISTRY[engine_name.lower()][0]
    else:
        raise ValueError(f"Unknown engine: {engine_name}. Available engines: {list(ENGINE_REGISTRY.keys())}")

def get_engine_config(engine_name: str):
    """Get engine config class by name"""
    if engine_name.lower() in ENGINE_REGISTRY:
        return ENGINE_REGISTRY[engine_name.lower()][1]
    else:
        raise ValueError(f"Unknown engine: {engine_name}. Available engines: {list(ENGINE_REGISTRY.keys())}")

def list_engines():
    """List all available engines"""
    return list(ENGINE_REGISTRY.keys())

def create_engine(engine_name: str, config=None):
    """Create an engine instance by name"""
    engine_class = get_engine(engine_name)
    config_class = get_engine_config(engine_name)
    
    if config is None:
        config = config_class()
    elif isinstance(config, dict):
        config = config_class(**config)
    elif not isinstance(config, config_class):
        raise ValueError(f"Config must be {config_class.__name__} instance or dict")
    
    return engine_class(config)
