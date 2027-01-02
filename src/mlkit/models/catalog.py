"""Define the catalog of supported estimators and their task metadata."""

from typing import Any, NotRequired, TypedDict

from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
)
from sklearn.svm import (
    SVC,
    SVR,
    LinearSVC,
    LinearSVR,
)
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)


class ModelCatalogEntry(TypedDict):
    """Task-specific estimator and its configuration."""

    estimator: type[BaseEstimator]
    default_params: dict[str, Any]
    supports_n_jobs: NotRequired[bool]
    search_space: NotRequired[dict[str, dict[str, Any]]]


MODEL_CATALOG: dict[str, dict[str, ModelCatalogEntry]] = {
    "dummy": {
        "classification": {
            "estimator": DummyClassifier,
            "default_params": {"strategy": "most_frequent"},
        },
        "regression": {
            "estimator": DummyRegressor,
            "default_params": {"strategy": "mean"},
        },
    },
    "nb": {
        "classification": {
            "estimator": GaussianNB,
            "default_params": {},
            "search_space": {
                "var_smoothing": {
                    "type": "float",
                    "low": 1e-12,
                    "high": 1e-6,
                    "log": True,
                },
            },
        }
    },
    "lr": {
        "classification": {
            "estimator": LogisticRegression,
            "default_params": {
                "max_iter": 100,
            },
            "search_space": {
                "C": {"type": "float", "low": 1e-4, "high": 1e2, "log": True},
            },
        }
    },
    "linreg": {
        "regression": {
            "estimator": LinearRegression,
            "supports_n_jobs": True,
            "default_params": {},
        }
    },
    "ridge": {
        "regression": {
            "estimator": Ridge,
            "default_params": {
                "alpha": 1.0,
            },
            "search_space": {
                "alpha": {
                    "type": "float",
                    "low": 1e-4,
                    "high": 1e3,
                    "log": True,
                },
            },
        }
    },
    "lasso": {
        "regression": {
            "estimator": Lasso,
            "default_params": {
                "alpha": 1.0,
                "max_iter": 5000,
            },
            "search_space": {
                "alpha": {
                    "type": "float",
                    "low": 1e-5,
                    "high": 1e1,
                    "log": True,
                },
            },
        }
    },
    "elasticnet": {
        "regression": {
            "estimator": ElasticNet,
            "default_params": {
                "alpha": 1.0,
                "l1_ratio": 0.5,
                "max_iter": 5000,
            },
            "search_space": {
                "alpha": {
                    "type": "float",
                    "low": 1e-5,
                    "high": 1e1,
                    "log": True,
                },
                "l1_ratio": {
                    "type": "float",
                    "low": 0.01,
                    "high": 0.99,
                },
            },
        }
    },
    "lsvm": {
        "classification": {
            "estimator": LinearSVC,
            "default_params": {},
            "search_space": {
                "C": {"type": "float", "low": 1e-4, "high": 1e2, "log": True},
            },
        },
        "regression": {
            "estimator": LinearSVR,
            "default_params": {
                "max_iter": 5000,
            },
            "search_space": {
                "C": {
                    "type": "float",
                    "low": 1e-4,
                    "high": 1e2,
                    "log": True,
                },
                "epsilon": {
                    "type": "float",
                    "low": 1e-3,
                    "high": 1.0,
                    "log": True,
                },
            },
        },
    },
    "svm": {
        "classification": {
            "estimator": SVC,
            "default_params": {
                "kernel": "rbf",
            },
            "search_space": {
                "C": {"type": "float", "low": 1e-4, "high": 1e2, "log": True},
            },
        },
        "regression": {
            "estimator": SVR,
            "default_params": {
                "kernel": "rbf",
            },
            "search_space": {
                "C": {
                    "type": "float",
                    "low": 1e-4,
                    "high": 1e2,
                    "log": True,
                },
                "epsilon": {
                    "type": "float",
                    "low": 1e-3,
                    "high": 1.0,
                    "log": True,
                },
            },
        },
    },
    "dt": {
        "classification": {
            "estimator": DecisionTreeClassifier,
            "default_params": {},
            "search_space": {
                "max_depth": {
                    "type": "categorical",
                    "choices": [None, 3, 5, 10, 20],
                },
                "min_samples_leaf": {"type": "int", "low": 5, "high": 100},
            },
        },
        "regression": {
            "estimator": DecisionTreeRegressor,
            "default_params": {},
            "search_space": {
                "max_depth": {
                    "type": "categorical",
                    "choices": [None, 3, 5, 10, 20],
                },
                "min_samples_leaf": {"type": "int", "low": 5, "high": 100},
            },
        },
    },
    "ada": {
        "classification": {
            "estimator": AdaBoostClassifier,
            "default_params": {
                "n_estimators": 100,
            },
            "search_space": {
                "n_estimators": {"type": "int", "low": 50, "high": 500},
                "learning_rate": {
                    "type": "float",
                    "low": 0.01,
                    "high": 2.0,
                    "log": True,
                },
            },
        },
        "regression": {
            "estimator": AdaBoostRegressor,
            "default_params": {
                "n_estimators": 100,
            },
            "search_space": {
                "n_estimators": {"type": "int", "low": 50, "high": 500},
                "learning_rate": {
                    "type": "float",
                    "low": 0.01,
                    "high": 2.0,
                    "log": True,
                },
            },
        },
    },
    "et": {
        "classification": {
            "estimator": ExtraTreesClassifier,
            "supports_n_jobs": True,
            "default_params": {},
            "search_space": {
                "n_estimators": {"type": "int", "low": 50, "high": 500},
                "max_depth": {
                    "type": "categorical",
                    "choices": [None, 5, 10, 20],
                },
                "min_samples_leaf": {"type": "int", "low": 5, "high": 100},
                "max_features": {
                    "type": "categorical",
                    "choices": ["sqrt", "log2", 1],
                },
            },
        },
        "regression": {
            "estimator": ExtraTreesRegressor,
            "supports_n_jobs": True,
            "default_params": {},
            "search_space": {
                "n_estimators": {"type": "int", "low": 50, "high": 500},
                "max_depth": {
                    "type": "categorical",
                    "choices": [None, 5, 10, 20],
                },
                "min_samples_leaf": {"type": "int", "low": 5, "high": 100},
                "max_features": {
                    "type": "categorical",
                    "choices": ["sqrt", "log2", 1],
                },
            },
        },
    },
    "rf": {
        "classification": {
            "estimator": RandomForestClassifier,
            "supports_n_jobs": True,
            "default_params": {},
            "search_space": {
                "n_estimators": {"type": "int", "low": 50, "high": 500},
                "max_depth": {
                    "type": "categorical",
                    "choices": [None, 5, 10, 20],
                },
                "min_samples_leaf": {"type": "int", "low": 5, "high": 100},
                "max_features": {
                    "type": "categorical",
                    "choices": ["sqrt", "log2", 1],
                },
            },
        },
        "regression": {
            "estimator": RandomForestRegressor,
            "supports_n_jobs": True,
            "default_params": {},
            "search_space": {
                "n_estimators": {"type": "int", "low": 50, "high": 500},
                "max_depth": {"type": "categorical", "choices": [None, 5, 10, 20]},
                "min_samples_leaf": {"type": "int", "low": 5, "high": 100},
                "max_features": {
                    "type": "categorical",
                    "choices": ["sqrt", "log2", 1],
                },
            },
        },
    },
    "hgb": {
        "classification": {
            "estimator": HistGradientBoostingClassifier,
            "default_params": {},
            "search_space": {
                "max_iter": {"type": "int", "low": 100, "high": 1000},
                "learning_rate": {
                    "type": "float",
                    "low": 0.01,
                    "high": 0.3,
                    "log": True,
                },
                "max_leaf_nodes": {"type": "int", "low": 8, "high": 128},
                "l2_regularization": {
                    "type": "float",
                    "low": 1e-8,
                    "high": 10.0,
                    "log": True,
                },
            },
        },
        "regression": {
            "estimator": HistGradientBoostingRegressor,
            "default_params": {},
            "search_space": {
                "max_iter": {"type": "int", "low": 100, "high": 1000},
                "learning_rate": {
                    "type": "float",
                    "low": 0.01,
                    "high": 0.3,
                    "log": True,
                },
                "max_leaf_nodes": {"type": "int", "low": 8, "high": 128},
                "l2_regularization": {
                    "type": "float",
                    "low": 1e-8,
                    "high": 10.0,
                    "log": True,
                },
            },
        },
    },
    "lgbm": {
        "classification": {
            "estimator": LGBMClassifier,
            "supports_n_jobs": True,
            "default_params": {"n_estimators": 5000, "subsample_freq": 1},
            "search_space": {
                "learning_rate": {
                    "type": "float",
                    "low": 0.01,
                    "high": 0.3,
                    "log": True,
                },
                "num_leaves": {"type": "int", "low": 8, "high": 256, "log": True},
                "min_child_samples": {"type": "int", "low": 5, "high": 100},
                "colsample_bytree": {"type": "float", "low": 0.5, "high": 1.0},
                "subsample": {"type": "float", "low": 0.5, "high": 1.0},
                "reg_lambda": {
                    "type": "float",
                    "low": 1e-8,
                    "high": 10.0,
                    "log": True,
                },
            },
        },
        "regression": {
            "estimator": LGBMRegressor,
            "supports_n_jobs": True,
            "default_params": {"n_estimators": 5000, "subsample_freq": 1},
            "search_space": {
                "learning_rate": {
                    "type": "float",
                    "low": 0.01,
                    "high": 0.3,
                    "log": True,
                },
                "num_leaves": {"type": "int", "low": 8, "high": 64, "log": True},
                "min_child_samples": {"type": "int", "low": 5, "high": 100},
                "colsample_bytree": {"type": "float", "low": 0.5, "high": 1.0},
                "subsample": {"type": "float", "low": 0.5, "high": 1.0},
                "reg_lambda": {
                    "type": "float",
                    "low": 1e-8,
                    "high": 10.0,
                    "log": True,
                },
            },
        },
    },
    "knn": {
        "classification": {
            "estimator": KNeighborsClassifier,
            "supports_n_jobs": True,
            "default_params": {
                "n_neighbors": 5,
                "weights": "uniform",
            },
            "search_space": {
                "n_neighbors": {"type": "int", "low": 3, "high": 25},
                "weights": {
                    "type": "categorical",
                    "choices": ["uniform", "distance"],
                },
            },
        },
        "regression": {
            "estimator": KNeighborsRegressor,
            "supports_n_jobs": True,
            "default_params": {
                "n_neighbors": 5,
                "weights": "uniform",
            },
            "search_space": {
                "n_neighbors": {"type": "int", "low": 3, "high": 25},
                "weights": {
                    "type": "categorical",
                    "choices": ["uniform", "distance"],
                },
            },
        },
    },
    "lda": {
        "classification": {
            "estimator": LinearDiscriminantAnalysis,
            "default_params": {},
            "search_space": {
                "tol": {"type": "float", "low": 1e-5, "high": 1e-1, "log": True},
            },
        }
    },
    "qda": {
        "classification": {
            "estimator": QuadraticDiscriminantAnalysis,
            "default_params": {
                "reg_param": 0.1,
            },
            "search_space": {
                "reg_param": {"type": "float", "low": 0.0, "high": 1.0},
            },
        }
    },
}
