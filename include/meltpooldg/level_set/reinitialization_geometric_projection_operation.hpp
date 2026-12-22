#pragma once

#include <deal.II/base/function.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <meltpooldg/core/scratch_data.hpp>
#include <meltpooldg/level_set/distance_search.hpp>
#include <meltpooldg/level_set/reinitialization_data.hpp>
#include <meltpooldg/level_set/reinitialization_geometric_projection_operator.hpp>
#include <meltpooldg/level_set/reinitialization_operation_base.hpp>
#include <meltpooldg/post_processing/generic_data_out.hpp>

#include <memory>

/**
 * @brief This operation reinitializes a continuous (FE_Q) level-set field to a signed-distance
 * function by a geometric redistancing: the L2 projection of the closest-point signed distance to
 * the zero level set.
 */

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Geometric projection reinitialization of a continuous level-set field.
   *
   * Let $\tilde\phi_h$ be the level set before the reinitialization with the zero level set
   * $\tilde\Gamma_h$. The reinitialized level set $\phi_h$ is the solution of one linear
   * system,
   *
   * $(\phi_h, v)_\Omega = (d, v)_\Omega$,
   *
   * with the signed distance $d(\boldsymbol{x}) = \mathrm{sign}(\tilde\phi_h(\boldsymbol{x}))
   * \min_K \mathrm{dist}(\boldsymbol{x}, \tilde\Gamma_h \cap K)$ to the zero level set of the
   * polynomials of $\tilde\phi_h$.
   *
   * @note The closest-point search requires axis-aligned square/cubic cells. Currently, the
   * distance is computed on the whole domain.
   *
   * @note Currently, the position of the zero level set is not enforced: the projection shifts it by the
   *   projection error of the signed distance, i.e., repeated reinitializations may accumulate a
   *   drift of the zero level set. This will be fixed by a constrained projection in the future.
   *
   * @tparam dim    Spatial dimension.
   * @tparam number Floating-point type.
   */
  template <int dim, typename number>
  class ReinitializationGeometricProjectionOperation
    : public ReinitializationOperationBase<dim, number>
  {
  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * @brief Constructor.
     *
     * @param scratch_data_in Reference to the used ScratchData object.
     * @param geometric_projection_data_in Parameters of the closest-point search.
     * @param linear_solver_data_in Parameters of the linear solver of the projection.
     * @param ls_dof_idx_in Index of the used dof-handler object for the level-set.
     * @param ls_quad_idx_in Index of the used quadrature object for the level-set.
     */
    ReinitializationGeometricProjectionOperation(
      const ScratchData<dim, dim, number>                   &scratch_data_in,
      const ReinitializationGeometricProjectionData<number> &geometric_projection_data_in,
      const LinearSolverData<number>                        &linear_solver_data_in,
      const unsigned int                                     ls_dof_idx_in,
      const unsigned int                                     ls_quad_idx_in);

    /**
     * @brief Perform one reinitialization of the level-set field.
     */
    void
    solve() override;

    /**
     * @brief Resizes the vectors to the size of the underlying DoF handler.
     *
     * After a call to this function the solve() function of the class can be utilized.
     */
    void
    reinit() override;

    /**
     * @brief Copies a solution field to @p solution_level_set.
     *
     * @param solution_level_set_in Given DoF vector for the discrete level-set field.
     */
    void
    set_initial_condition(const VectorType &solution_level_set_in) override;

    /**
     * @brief Sets the initial conditions of the level set field based on the analytical function.
     *
     * @param initial_field_function Given analytical function which is used for the interpolation to
     * the discrete space.
     */
    void
    set_initial_condition(const dealii::Function<dim> &initial_field_function) override;

    /**
     * @brief Access the level-set field (const version).
     */
    const VectorType &
    get_level_set() const override;

    /**
     * @brief Access the level-set field (mutable version).
     */
    VectorType &
    get_level_set() override;

    /**
     * @brief Attach the level-set field to an external container.
     *
     * @param vectors Vector of pointers to distributed vectors to be extended.
     */
    void
    attach_vectors([[maybe_unused]] std::vector<VectorType *> &vectors) override;

    /**
     * @brief Attach the level-set field for output.
     *
     * @param data_out Data output object.
     */
    void
    attach_output_vectors(GenericDataOut<dim, number> &data_out) const override;

  private:
    /// Scratch data object
    const ScratchData<dim, dim, number> &scratch_data;

    /// Parameters of the closest-point search
    const ReinitializationGeometricProjectionData<number> &geometric_projection_data;

    /// Parameters of the linear solver of the projection
    const LinearSolverData<number> &linear_solver_data;

    /// Index of the DoFHandler of the level set
    const unsigned int ls_dof_idx;

    /// Index of the quadrature of the level set
    const unsigned int ls_quad_idx;

    /// Reinitialized level-set field (primary solution vector of this class)
    VectorType level_set;

    /// Right-hand side of the projection
    VectorType rhs;

    /// Matrix-free operator of the projection
    std::unique_ptr<ReinitializationGeometricProjectionOperator<dim, number>> projection_operator;
  };
} // namespace MeltPoolDG::LevelSet
