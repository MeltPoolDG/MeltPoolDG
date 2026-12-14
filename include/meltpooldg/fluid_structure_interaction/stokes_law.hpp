#pragma once

#include <deal.II/base/point.h>
#include <deal.II/base/vectorization.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/matrix_free/matrix_free.h>

#include <meltpooldg/compressible_flow/data_types.hpp>
#include <meltpooldg/compressible_flow/material.hpp>
#include <meltpooldg/compressible_flow/state_views_n_species.hpp>
#include <meltpooldg/compressible_flow/utils.hpp>
#include <meltpooldg/fluid_structure_interaction/fluid_structure_interaction_data.hpp>
#include <meltpooldg/particles/obstacle_field.hpp>

namespace MeltPoolDG
{
  /**
   * Computation of the force that the fluid exerts on spherical particles based on Stokes' law.
   *
   * @tparam n_species Number of species of the compressible flow solver. The solution of the flow
   * field is expected to hold the corresponding number of conserved variables.
   */
  template <int dim, typename number, typename ObstacleType, int n_species = 1>
  struct StokesLawSphericalParticleForce
  {
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * @brief Constructor. Stores all relevant data internally.
     *
     * @param solution Reference to the solution of the flow field.
     * @param matrix_free MatrixFree object and corresponding relevant indices.
     * @param material Material data of the fluid. It is used to compute the dynamic viscosity of
     * the fluid at the particle centers.
     */
    StokesLawSphericalParticleForce(const VectorType                                  &solution,
                                    const MatrixFreeContext<dim, number>              &matrix_free,
                                    const CompressibleFlow::MaterialPhaseData<number> &material);

    /**
     * Computes the hydrodynamic force exerted by the fluid on all obstacles in the provided
     * obstacle field. The force on each obstacle is evaluated using Stokes' law (valid for Re <<
     * 1!), based on the translational velocity of the particle at its center and the fluid velocity
     * at the same location:
     * @f[
     *   \mathbf{F} = 6 \pi \mu R \left( \mathbf{u}_f - \mathbf{u}_p \right).
     * @f]
     * The dynamic viscosity \f(\mu\f) is evaluated from the fluid state at the particle center. For
     * multiple species, it is the viscosity of the mixture.
     *
     * @param obstacle_field Reference to the obstacle field containing the obstacles for which
     * the force will be computed.
     */

    void
    add_load_to_obstacles(ObstacleField<dim, number, ObstacleType> &obstacle_field) const;

  private:
    /// Matrix free object and corresponding relevant indices used by the compressible flow solver.
    const MatrixFreeContext<dim, number> matrix_free;

    /// Solution of the flow field.
    const VectorType &solution;

    /// Material data of the fluid.
    const CompressibleFlow::MaterialPhaseData<number> material;
  };

  /**
   * This class applies a penalty force to the fluid equations to account for the presence of
   * particles. The penalty term is derived from Stokes' law and effectively introduces the Stokes
   * drag as a forcing term within the fluid momentum equations.
   *
   * The approach follows the method proposed by Chen et al.
   * (https://doi.org/10.1016/j.actamat.2020.06.033) in the context of vapor–particle interactions
   * during metal additive manufacturing.
   */
  template <int dim, typename number, typename ObstacleType, int n_species = 1>
  struct StokesLawFluidForce final
    : public CompressibleFlow::ExternalFlowForce<dim, number, n_species>
  {
    using ConservedVariablesType = CompressibleFlow::ConservedVariablesType<dim, number, n_species>;
    using VectorType             = dealii::LinearAlgebra::distributed::Vector<number>;

  public:
    /**
     * Constructor that stores relevant data internally.
     *
     * @param solution Reference to the solution of the flow field.
     * @param obstacle_handler Reference to the obstacle handler managing obstacles in the domain.
     * @param material Material data of the fluid.
     */
    StokesLawFluidForce(const VectorType                                  &solution,
                        ObstacleField<dim, number, ObstacleType>          &obstacle_handler,
                        const MatrixFreeContext<dim, number>              &matrix_free,
                        const CompressibleFlow::MaterialPhaseData<number> &material);

    /**
     * This function computes the penalty term for the cells in the given cell batch. The method
     * applied here restricts the penalty force to the cell that contains the corresponding particle
     * center. Using Stokes' law, the hydrodynamic force on the particle and, by Newton’s third law,
     * the equal and opposite force exerted on the fluid, is evaluated and incorporated as a penalty
     * term in the fluid momentum equations. The dynamic viscosity in Stokes' law is evaluated from
     * the fluid state at the particle center. For multiple species, it is the viscosity of the
     * mixture.
     *
     * @param time_step_size The current time-step size.
     * @param cell_batch_id The ID of the cell batch for which to compute the penalty term.
     * @param q_point Coordinates at which the penalty term is evaluated.
     * @param w_q View of the conserved variables evaluated at the given coordinates.
     * @param result View of the conserved variables to which the penalty term at the specified
     * points is added.
     */
    void
    value(
      number                                                     time_step_size,
      unsigned int                                               cell_batch_id,
      const dealii::Point<dim, dealii::VectorizedArray<number>> &q_point,
      CompressibleFlow::NSpeciesDofStateView<dim, n_species, number, const ConservedVariablesType>
                                                                                             w_q,
      CompressibleFlow::NSpeciesDofStateView<dim, n_species, number, ConservedVariablesType> result)
      override;

  private:
    /// Solution of the flow field.
    const VectorType &solution;

    /// Material data of the fluid.
    const CompressibleFlow::MaterialPhaseData<number> material;

    /// Data on the matrix free context associated with the compressible flow solver for which the
    /// penalty force is computed.
    const MatrixFreeContext<dim, number> matrix_free;

    /// Reference to the obstacle handler managing obstacles in the domain.
    ObstacleField<dim, number, ObstacleType> &obstacle_handler;
  };

} // namespace MeltPoolDG
