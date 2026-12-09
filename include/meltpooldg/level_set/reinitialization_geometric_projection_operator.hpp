#pragma once

#include <deal.II/lac/la_parallel_vector.h>

#include <meltpooldg/core/operator_base.hpp>
#include <meltpooldg/core/scratch_data.hpp>
#include <meltpooldg/level_set/distance_search.hpp>
#include <meltpooldg/utilities/fe_integrator.hpp>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Matrix-free operator of the geometric projection reinitialization: the L2 projection
   *
   * $(\phi_h, v)_\Omega = (d, v)_\Omega,$
   *
   * of the signed distance $d$ to the zero level set of the level set before the
   * reinitialization. The right-hand side is evaluated at the quadrature points of the matrix-free
   * object.
   *
   * @tparam dim    Spatial dimension.
   * @tparam number Floating-point type.
   */
  template <int dim, typename number>
  class ReinitializationGeometricProjectionOperator : public OperatorMatrixFree<dim, number>
  {
    using OperatorMatrixFree<dim, number>::vmult;
    using OperatorMatrixFree<dim, number>::create_rhs;

  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * @brief Constructor.
     *
     * @param scratch_data_in Reference to the used ScratchData object.
     * @param ls_dof_idx_in Index of the used dof-handler object in @p scratch_data_in for the
     * level set.
     * @param ls_quad_idx_in Index of the used quadrature object in @p scratch_data_in.
     */
    ReinitializationGeometricProjectionOperator(
      const ScratchData<dim, dim, number> &scratch_data_in,
      const unsigned int                   ls_dof_idx_in,
      const unsigned int                   ls_quad_idx_in);

    /**
     * @brief Apply the mass-operator $(\phi_h, v)_\Omega$ in a matrix-free fashion.
     *
     * @param dst  Output vector.
     * @param src  Input vector.
     */
    void
    vmult(VectorType &dst, const VectorType &src) const final;

    /**
     * @brief Compute the right-hand side $(d, v)_\Omega$ of the projection with the signed
     * distance $d(\boldsymbol{x}) = \mathrm{sign}(\tilde\phi_h(\boldsymbol{x}))
     * \mathrm{dist}(\boldsymbol{x}, \tilde\Gamma_h)$.
     *
     * @param rhs Right-hand side vector.
     * @param level_set Level set before the reinitialization $\tilde\phi_h$.
     * @param search Closest-point search on the zero level set $\tilde\Gamma_h$ of
     * @p level_set. The zero level set must exist.
     */
    void
    create_rhs(VectorType                        &rhs,
               const VectorType                  &level_set,
               const DistanceSearch<dim, number> &search) const;

  private:
    /// Scratch data object
    const ScratchData<dim, dim, number> &scratch_data;

    /// Index of the DoFHandler of the level set
    const unsigned int ls_dof_idx;

    /// Index of the quadrature of the level set
    const unsigned int ls_quad_idx;
  };
} // namespace MeltPoolDG::LevelSet
