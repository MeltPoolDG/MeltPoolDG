#pragma once

#include <deal.II/base/exceptions.h>
#include <deal.II/base/parameter_handler.h>

#include <meltpooldg/core/finite_element_data.hpp>
#include <meltpooldg/linear_algebra/linear_solver_data.hpp>
#include <meltpooldg/linear_algebra/nonlinear_solver_data.hpp>
#include <meltpooldg/linear_algebra/predictor_data.hpp>
#include <meltpooldg/time_integration/time_integrator_data.hpp>
#include <meltpooldg/utilities/enum.hpp>

#include <limits>
#include <string>

namespace MeltPoolDG::LevelSet
{
  BETTER_ENUM(InterfaceThicknessParameterType,
              char,
              // epsilon = value * cell size
              // interface thickness = value * 6 * cell size
              proportional_to_cell_size,
              // epsilon = value
              // interface thickness = value * 6
              absolute_value,
              // epsilon = value * cell size / 6
              // interface thickness = value * cell size
              number_of_cells_across_interface)

  BETTER_ENUM(HyperbolicWeightingFunctionType, char, smoothed_signum, initial_levelset)

  BETTER_ENUM(ModelType,
              char,
              // hyperbolic reinitialization (Olsson et al., 2007)
              olsson2007,
              // elliptic reinitialization (Adams et al., 2019)
              elliptic,
              // geometric signed-distance solver
              geometric,
              // L2 projection of the closest-point signed distance to the zero level set
              geometric_projection)

  BETTER_ENUM(InterfaceConstraintType,
              char,
              // no enforcement of the initial interface position
              none,
              // penalty term integrated over the interface
              surface_penalty,
              // fix the DoFs of all cells intersected by the interface (Dirichlet constraints)
              dirichlet)

  template <typename number>
  struct ReinitializationEllipticData
  {
    number      penalty_parameter               = 0.;
    std::string nonlinear_solver_type           = "fixed point";
    number      interior_penalty_scaling_factor = 10.;

    NonlinearSolverData<number> nlsolve{
      .max_nonlinear_iterations       = 5,
      .field_correction_tolerance     = std::numeric_limits<number>::min(),
      .residual_tolerance             = std::numeric_limits<number>::min(),
      .max_nonlinear_iterations_alt   = 0,
      .field_correction_tolerance_alt = std::numeric_limits<number>::min(),
      .residual_tolerance_alt         = std::numeric_limits<number>::min(),
      .verbosity_level                = 1,
    };

    void
    add_parameters(dealii::ParameterHandler &prm);
  };

  template <typename number>
  struct ReinitializationGeometricData
  {
    number max_distance = 0.9 * std::numeric_limits<number>::max();

    bool transform_to_tanh = true;

    unsigned int verbosity = 0;

    void
    add_parameters(dealii::ParameterHandler &prm);
  };

  /**
   * @brief Parameters of the geometric projection reinitialization.
   *
   * @tparam number Floating-point type.
   */
  template <typename number>
  struct ReinitializationGeometricProjectionData
  {
    /// Maximum number of Newton iterations of the closest-point search per cut cell.
    unsigned int max_newton_iterations = 20;

    /// Tolerance of the Newton update of the closest point, in unit coordinates of the cell
    /// (i.e., relative to the cell size).
    number newton_tolerance = 1.e-10;

    /**
     * @brief Add the parameters to the ParameterHandler in the subsection "geometric projection".
     *
     * @param prm The ParameterHandler to which the parameters are added.
     */
    void
    add_parameters(dealii::ParameterHandler &prm);

    /**
     * @brief Check the parameters.
     *
     * @param fe Finite element data of the level set.
     * @param linear_solver Parameters of the linear solver of the projection.
     *
     * @throws If the finite element is not FE_Q, if the linear solver is not matrix-free or uses a
     * preconditioner, or if the Newton tolerance is not positive.
     */
    void
    check_input_parameters(const FiniteElementData        &fe,
                           const LinearSolverData<number> &linear_solver) const;
  };


  template <typename number>
  struct ReinitializationHyperbolicData
  {
    struct PseudoTimeSteppingData
    {
      unsigned int max_n_steps             = 5;
      number       pseudo_time_step_size   = -1;
      number       pseudo_time_step_factor = 1.0;
      int          n_initial_steps         = -1;
      number       tolerance               = std::numeric_limits<number>::min();
    } pseudo_time_stepping;

    struct CG
    {
      std::string implementation              = "meltpooldg";
      number      tangential_diffusion_factor = 0.0;
      number      interface_penalty_parameter = 0.0;

      InterfaceConstraintType interface_constraint_type = InterfaceConstraintType::none;
    } cg;

    struct DG
    {
      number factor_diffusivity = 0.25;
      number IP_diffusion       = 100.0;

      bool use_const_gradient_in_RI   = false;
      bool do_CFL_based_time_stepping = false;

      TimeIntegration::TimeIntegratorData<number> time_integration_data =
        TimeIntegration::TimeIntegratorData<number>(
          TimeIntegration::TimeIntegratorSchemes::LSRK_stage_5_order_4);

      TimeIntegration::TimeIntegratorData<number> IMEX_integration_data =
        TimeIntegration::TimeIntegratorData<number>(
          TimeIntegration::TimeIntegratorSchemes::not_initialized);

      number CFL                                 = 1.0;
      number avoid_zero_division_smoothed_signum = 1e-16;
      number signum_smoothness_paramater         = 2.0;

      bool use_directed_diffusion_stabilization = false;

      HyperbolicWeightingFunctionType hyperbolic_weighting_function_type =
        HyperbolicWeightingFunctionType::smoothed_signum;

      bool use_spatially_constant_diffusion    = true;
      bool use_interface_movement_penalization = false;

      number gradient_error_time_derivative_threshold = 1e-16;
    } dg;

    void
    add_parameters(dealii::ParameterHandler &prm);

    void
    post();

    void
    check_input_parameters(
      const FiniteElementData               &fe,
      const LinearSolverData<number>        &linear_solver,
      const InterfaceThicknessParameterType &interface_thickness_parameter_type) const;
  };

  template <typename number>
  struct ReinitializationData
  {
    ReinitializationData();

    bool enable = true;

    FiniteElementData fe;

    ModelType modeltype = ModelType::olsson2007;

    PredictorData predictor;

    LinearSolverData<number> linear_solver;

    ReinitializationEllipticData<number> elliptic;

    ReinitializationHyperbolicData<number> hyperbolic;

    ReinitializationGeometricData<number> geometric;

    ReinitializationGeometricProjectionData<number> geometric_projection;

    struct InterfaceThickness
    {
      InterfaceThicknessParameterType type =
        InterfaceThicknessParameterType::proportional_to_cell_size;

      number value = 0.5;
    } interface_thickness_parameter;

    void
    add_parameters(dealii::ParameterHandler &prm);

    void
    check_input_parameters(const bool normal_vec_do_matrix_free) const;

    void
    post(const FiniteElementData &base_fe_data);

    template <typename number2>
    number2
    compute_interface_thickness_parameter_epsilon(const number2 cell_size) const
    {
      switch (interface_thickness_parameter.type)
        {
          case InterfaceThicknessParameterType::proportional_to_cell_size:
            return cell_size * interface_thickness_parameter.value;
          case InterfaceThicknessParameterType::absolute_value:
            return interface_thickness_parameter.value;
          case InterfaceThicknessParameterType::number_of_cells_across_interface:
            return interface_thickness_parameter.value * cell_size / 6.;
          default:
            AssertThrow(false, dealii::ExcNotImplemented());
            return 0.0;
        }
    }
  };
} // namespace MeltPoolDG::LevelSet
