# Ported into pyFBS from pyhbm (branch vandcard_DLFT, commit 462a081).
"""Nonlinear FBS solver ported from pyhbm: multi-harmonic balance + numerical
path continuation with AFT and DLFT normal contact, consuming FRFs through the
FRFProvider interface (NumericalFRF / ExperimentalFRF)."""

from .dynamical_system import (
    FBSSetup,
    FBS_System,
    FBS_SystemComplexStiffness,
    FBS_SystemComplexStiffnessExperimental
)

from .frequency_domain import (
    Fourier,
    Fourier_Real,
    FourierOmegaPoint,
    ExtendedOmegaPoint,
    JacobianFourier,
    JacobianFourier_Real,
    block_diag_stack_to_RI,
)

from .frf_provider import (
    FRFProvider,
    NumericalFRF,
    ExperimentalFRF,
    ModalVPFRF,
    BlockDiagonalFRF,
    AmplitudeFRFProvider,
    ExperimentalAmplitudeFRF,
)

from .nonlinear_method import (
    NonlinearMethod,
    AFT,
    DLFTContact,
    DLFTContactAFT,
    ComplexStiffness,
    CombinedJointLaw,
)

from .hbm_problems import FBSProblem, FBSProblem_inc_rigid

from .numerical_continuation.corrector_step import (
    NewtonRaphson,
    NewtonKrylov,
    CorrectorParameterization,
    OrthogonalParameterization,
    ArcLengthParameterization,
)

from .numerical_continuation.predictor_step import (
    Predictor,
    TangentPredictorRobust,
    TangentPredictorOne,
    TangentPredictorTwo,
    TangentPredictorBordered,
    TangentPredictorKrylov,
    SecantPredictor,
    StepLengthAdaptation,
    ExponentialAdaptation,
    BiExponentialAdaptation,
)

from .core import (
    SolutionSet,
    FrequencySweepResult,
    HarmonicBalanceMethod,
)

from .finite_difference import (
    ForwardDifference,
    CentralDifference,
    FiniteDifferenceJacobian
)

from .JFNK import (
    EpsilonParameter,
    NitsolStep,
    JacobianVectorProduct,
    FiniteDifferenceJVP,
    Preconditioner,
    IdentityPreconditioner,
    DelayedPreconditioner,
    FullJacobianPreconditioner,
    KrylovSolver,
    ScipyGMRES,
)

__all__ = [
    "FBSSetup", "FBS_System", "FBS_SystemComplexStiffness", "FBS_SystemComplexStiffnessExperimental",
    "Fourier", "Fourier_Real", "FourierOmegaPoint", "ExtendedOmegaPoint",
    "JacobianFourier", "JacobianFourier_Real", "block_diag_stack_to_RI",
    "FRFProvider", "NumericalFRF", "ExperimentalFRF", "ModalVPFRF", "BlockDiagonalFRF", "AmplitudeFRFProvider", "ExperimentalAmplitudeFRF",
    "NonlinearMethod", "AFT", "DLFTContact", "DLFTContactAFT", "ComplexStiffness", "CombinedJointLaw",
    "FBSProblem", "FBSProblem_inc_rigid",
    "NewtonRaphson", "NewtonKrylov", "CorrectorParameterization",
    "OrthogonalParameterization", "ArcLengthParameterization",
    "Predictor", "TangentPredictorRobust", "TangentPredictorOne",
    "TangentPredictorTwo", "TangentPredictorBordered",
    "TangentPredictorKrylov", "SecantPredictor",
    "StepLengthAdaptation", "ExponentialAdaptation", "BiExponentialAdaptation",
    "SolutionSet", "FrequencySweepResult", "HarmonicBalanceMethod",
    "ForwardDifference", "CentralDifference", "FiniteDifferenceJacobian",
    "EpsilonParameter", "NitsolStep", "JacobianVectorProduct", "FiniteDifferenceJVP",
    "Preconditioner", "IdentityPreconditioner", "DelayedPreconditioner",
    "FullJacobianPreconditioner", "KrylovSolver", "ScipyGMRES",
]
