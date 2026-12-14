#include <deal.II/base/array_view.h>
#include <deal.II/base/mpi_remote_point_evaluation.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>

#include <deal.II/dofs/dof_accessor.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/fe_point_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>

#include <deal.II/particles/particle_accessor.h>

#include <meltpooldg/compressible_flow/utils.hpp>
#include <meltpooldg/fluid_structure_interaction/fluid_structure_interaction_data.hpp>
#include <meltpooldg/fluid_structure_interaction/stokes_law.hpp>
#include <meltpooldg/particles/obstacle_field.hpp>
#include <meltpooldg/particles/obstacle_forces.hpp>
#include <meltpooldg/particles/particle.hpp>
#include <meltpooldg/utilities/fe_integrator.hpp>

#include <numbers>


template <int dim, typename number, typename ObstacleType, int n_species>
MeltPoolDG::StokesLawSphericalParticleForce<dim, number, ObstacleType, n_species>::
  StokesLawSphericalParticleForce(const VectorType                                  &solution,
                                  const MatrixFreeContext<dim, number>              &matrix_free,
                                  const CompressibleFlow::MaterialPhaseData<number> &material)
  : matrix_free(matrix_free)
  , solution(solution)
  , material(material)
{}

template <int dim, typename number, typename ObstacleType, int n_species>
void
MeltPoolDG::StokesLawSphericalParticleForce<dim, number, ObstacleType, n_species>::
  add_load_to_obstacles(ObstacleField<dim, number, ObstacleType> &obstacle_field) const
{
  for (DEMParticleAccessor<dim, number> &particle : obstacle_field.locally_owned_particle_range())
    {
      dealii::FEPointEvaluation<CompressibleFlow::n_conserved_variables<dim, n_species>, dim>
                                 fe_point_eval(*matrix_free.mf.get_mapping_info().mapping,
                      matrix_free.mf.get_dof_handler(matrix_free.dof_idx).get_fe(),
                      dealii::UpdateFlags::update_values);
      dealii::Point<dim, number> coordinates_on_unit_cell =
        matrix_free.mf.get_mapping_info().mapping->transform_real_to_unit_cell(
          particle.get_surrounding_cell(), particle.get_location());

      fe_point_eval.reinit(particle.get_surrounding_cell(),
                           dealii::ArrayView<dealii::Point<dim, number>>(coordinates_on_unit_cell));
      auto dof_cell = particle.get_surrounding_cell()->as_dof_handler_iterator(
        matrix_free.mf.get_dof_handler(matrix_free.dof_idx));
      dealii::Vector<number> dof_values(dof_cell->get_fe().n_dofs_per_cell());
      dof_cell->get_dof_values(solution, dof_values);
      fe_point_eval.evaluate(dof_values, dealii::EvaluationFlags::values);

      const CompressibleFlow::ConservedVariablesType<dim, number, n_species, number> w =
        fe_point_eval.get_value(0);
      const CompressibleFlow::NSpeciesDofStateView<
        dim,
        n_species,
        number,
        const CompressibleFlow::ConservedVariablesType<dim, number, n_species, number>>
        fluid_state(w, material);

      dealii::Tensor<1, dim> particle_force =
        6. * std::numbers::pi * particle.radius() *
        (fluid_state.velocity() - particle.linear_velocity()) * fluid_state.dynamic_viscosity();
      particle.add_force(particle_force);
    }
}

template <int dim, typename number, typename ObstacleType, int n_species>
MeltPoolDG::StokesLawFluidForce<dim, number, ObstacleType, n_species>::StokesLawFluidForce(
  const dealii::LinearAlgebra::distributed::Vector<number> &solution,
  ObstacleField<dim, number, ObstacleType>                 &obstacle_handler,
  const MatrixFreeContext<dim, number>                     &matrix_free,
  const CompressibleFlow::MaterialPhaseData<number>        &material)
  : solution(solution)
  , material(material)
  , matrix_free(matrix_free)
  , obstacle_handler(obstacle_handler)
{}

template <int dim, typename number, typename ObstacleType, int n_species>
void
MeltPoolDG::StokesLawFluidForce<dim, number, ObstacleType, n_species>::value(
  const number,
  const unsigned int cell_batch_id,
  const dealii::Point<dim, dealii::VectorizedArray<number>> &,
  CompressibleFlow::NSpeciesDofStateView<dim, n_species, number, const ConservedVariablesType>,
  CompressibleFlow::NSpeciesDofStateView<dim, n_species, number, ConservedVariablesType> result)
{
  std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>> cell_iterators =
    cells_in_cell_batch(matrix_free.mf, cell_batch_id);

  dealii::Tensor<1, dim, dealii::VectorizedArray<number>> cell_penalty_force;
  for (unsigned int i = 0; i < cell_iterators.size(); ++i)
    {
      const auto &cell = cell_iterators[i];
      if (cell->state() == dealii::IteratorState::valid)
        {
          const number cell_volume = cell->measure();

          for (const DEMParticleAccessor<dim, number> &particle :
               obstacle_handler.particles_in_cell(cell))
            {
              dealii::FEPointEvaluation<CompressibleFlow::n_conserved_variables<dim, n_species>,
                                        dim>
                                         fe_point_eval(*matrix_free.mf.get_mapping_info().mapping,
                              matrix_free.mf.get_dof_handler(matrix_free.dof_idx).get_fe(),
                              dealii::UpdateFlags::update_values);
              dealii::Point<dim, number> coordinates_on_unit_cell =
                matrix_free.mf.get_mapping_info().mapping->transform_real_to_unit_cell(
                  particle.get_surrounding_cell(), particle.get_location());

              fe_point_eval.reinit(particle.get_surrounding_cell(),
                                   dealii::ArrayView<dealii::Point<dim, number>>(
                                     coordinates_on_unit_cell));
              auto dof_cell = particle.get_surrounding_cell()->as_dof_handler_iterator(
                matrix_free.mf.get_dof_handler(matrix_free.dof_idx));
              dealii::Vector<number> dof_values(dof_cell->get_fe().n_dofs_per_cell());
              dof_cell->get_dof_values(solution, dof_values);
              fe_point_eval.evaluate(dof_values, dealii::EvaluationFlags::values);

              const CompressibleFlow::ConservedVariablesType<dim, number, n_species, number>
                conserved_variables = fe_point_eval.get_value(0);
              const CompressibleFlow::NSpeciesDofStateView<
                dim,
                n_species,
                number,
                const CompressibleFlow::ConservedVariablesType<dim, number, n_species, number>>
                fluid_state(conserved_variables, material);

              // compute force contribution according to Stokes' law with the fluid velocity and
              // viscosity at the particle location
              dealii::Tensor<1, dim, number> individual_particle_force =
                -6. * std::numbers::pi * particle.radius() *
                (fluid_state.velocity() - particle.linear_velocity()) *
                fluid_state.dynamic_viscosity();

              for (int j = 0; j < dim; ++j)
                cell_penalty_force[j][i] += individual_particle_force[j] / cell_volume;
            }
        }
    }

  for (unsigned int d = 0; d < dim; ++d)
    result.momentum(d) += cell_penalty_force[d];
}

template struct MeltPoolDG::
  StokesLawSphericalParticleForce<1, double, MeltPoolDG::SphericalParticle<1, double>, 1>;
template struct MeltPoolDG::
  StokesLawSphericalParticleForce<2, double, MeltPoolDG::SphericalParticle<2, double>, 1>;
template struct MeltPoolDG::
  StokesLawSphericalParticleForce<3, double, MeltPoolDG::SphericalParticle<3, double>, 1>;
template struct MeltPoolDG::
  StokesLawSphericalParticleForce<1, double, MeltPoolDG::SphericalParticle<1, double>, 2>;
template struct MeltPoolDG::
  StokesLawSphericalParticleForce<2, double, MeltPoolDG::SphericalParticle<2, double>, 2>;
template struct MeltPoolDG::
  StokesLawSphericalParticleForce<3, double, MeltPoolDG::SphericalParticle<3, double>, 2>;


template struct MeltPoolDG::
  StokesLawFluidForce<1, double, MeltPoolDG::SphericalParticle<1, double>, 1>;
template struct MeltPoolDG::
  StokesLawFluidForce<2, double, MeltPoolDG::SphericalParticle<2, double>, 1>;
template struct MeltPoolDG::
  StokesLawFluidForce<3, double, MeltPoolDG::SphericalParticle<3, double>, 1>;
template struct MeltPoolDG::
  StokesLawFluidForce<1, double, MeltPoolDG::SphericalParticle<1, double>, 2>;
template struct MeltPoolDG::
  StokesLawFluidForce<2, double, MeltPoolDG::SphericalParticle<2, double>, 2>;
template struct MeltPoolDG::
  StokesLawFluidForce<3, double, MeltPoolDG::SphericalParticle<3, double>, 2>;
