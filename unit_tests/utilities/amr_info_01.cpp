#include <gtest/gtest.h>

#include <deal.II/base/point.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_dgq.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <meltpooldg/utilities/amr_info.hpp>

constexpr int dim = 2;
using number      = double;

/**
 * This test checks that AMRInfo::collect_mesh_info() returns the global number of cells, the global
 * number of DoFs of each registered DoFHandler in the order of registration and the minimum and
 * maximum cell size of a distributed mesh.
 *
 * The test sets up a unit square with two global refinements, i.e., 16 cells of size 0.25, and
 * refines the cell at the origin once more, such that the mesh has 19 cells and the smallest cells
 * have the size 0.125. Two DoFHandlers with FE_DGQ elements of degree one and two, i.e., with four
 * and nine DoFs per cell, are registered in this order.
 *
 * The computed mesh information is then checked to match these numbers.
 */
TEST(AMRInfoTest, CollectMeshInfo)
{
  dealii::parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  dealii::GridGenerator::hyper_cube(tria);
  tria.refine_global(2);

  for (const dealii::Triangulation<dim>::active_cell_iterator &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned() and cell->point_inside(dealii::Point<dim>(0.1, 0.1)))
      cell->set_refine_flag();
  tria.execute_coarsening_and_refinement();

  const dealii::FE_DGQ<dim> fe_linear(1);
  dealii::DoFHandler<dim>   dof_handler_linear(tria);
  dof_handler_linear.distribute_dofs(fe_linear);

  const dealii::FE_DGQ<dim> fe_quadratic(2);
  dealii::DoFHandler<dim>   dof_handler_quadratic(tria);
  dof_handler_quadratic.distribute_dofs(fe_quadratic);

  MeltPoolDG::AMR::AMRInfo<dim, number> amr_info(tria);
  amr_info.add_dof_handler("linear", dof_handler_linear);
  amr_info.add_dof_handler("quadratic", dof_handler_quadratic);
  const MeltPoolDG::AMR::MeshInfo<number> info = amr_info.collect_mesh_info();

  EXPECT_EQ(info.n_cells, 19u);
  ASSERT_EQ(info.n_dofs.size(), 2u);
  EXPECT_EQ(info.n_dofs[0], 19u * 4u);
  EXPECT_EQ(info.n_dofs[1], 19u * 9u);
  EXPECT_NEAR(info.min_cell_size, 0.125, 1e-12);
  EXPECT_NEAR(info.max_cell_size, 0.25, 1e-12);
}

/**
 * This test checks that AMRInfo counts the cells of a coarsened family together with a refined
 * cell elsewhere in the same refinement.
 *
 * The test sets up a unit square with two global refinements and refines the cell at the origin
 * once more. In the counted refinement, all four children of that cell are flagged for coarsening
 * and the cell in the opposite corner is flagged for refinement, such that four cells are merged
 * into their parent and one cell is refined.
 *
 * The computed numbers of refined and coarsened cells are then checked to be one and four.
 */
TEST(AMRInfoTest, CountCoarsenedFamilyAndRefinedCell)
{
  dealii::parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  dealii::GridGenerator::hyper_cube(tria);
  tria.refine_global(2);

  for (const dealii::Triangulation<dim>::active_cell_iterator &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned() and cell->point_inside(dealii::Point<dim>(0.1, 0.1)))
      cell->set_refine_flag();
  tria.execute_coarsening_and_refinement();

  const dealii::FE_DGQ<dim> fe(1);
  dealii::DoFHandler<dim>   dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  MeltPoolDG::AMR::AMRInfo<dim, number> amr_info(tria);
  amr_info.add_dof_handler("", dof_handler);

  for (const dealii::Triangulation<dim>::active_cell_iterator &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        if (cell->level() == 3)
          cell->set_coarsen_flag();
        else if (cell->point_inside(dealii::Point<dim>(0.9, 0.9)))
          cell->set_refine_flag();
      }

  amr_info.prepare_for_coarsening_and_refinement();
  tria.execute_coarsening_and_refinement();
  dof_handler.distribute_dofs(fe);
  amr_info.unpack();

  EXPECT_EQ(amr_info.n_refined_cells(), 1u);
  EXPECT_EQ(amr_info.n_coarsened_cells(), 4u);
}

/**
 * This test checks that AMRInfo also counts the cells that are refined to keep the 2:1 balance of
 * the mesh, although they were not flagged for refinement.
 *
 * The test sets up a unit square with one global refinement and refines the lower left cell once
 * more. In the counted refinement, only the child of that cell at the lower right is flagged for
 * refinement. Its children would be two levels finer than the lower right cell of the mesh, such
 * that this cell is refined as well.
 *
 * The computed numbers of refined and coarsened cells are then checked to be two and zero.
 */
TEST(AMRInfoTest, CountCellsRefinedForBalance)
{
  dealii::parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  dealii::GridGenerator::hyper_cube(tria);
  tria.refine_global(1);

  for (const dealii::Triangulation<dim>::active_cell_iterator &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned() and cell->point_inside(dealii::Point<dim>(0.25, 0.25)))
      cell->set_refine_flag();
  tria.execute_coarsening_and_refinement();

  const dealii::FE_DGQ<dim> fe(1);
  dealii::DoFHandler<dim>   dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  MeltPoolDG::AMR::AMRInfo<dim, number> amr_info(tria);
  amr_info.add_dof_handler("", dof_handler);

  for (const dealii::Triangulation<dim>::active_cell_iterator &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned() and cell->point_inside(dealii::Point<dim>(0.375, 0.125)))
      cell->set_refine_flag();

  amr_info.prepare_for_coarsening_and_refinement();
  tria.execute_coarsening_and_refinement();
  dof_handler.distribute_dofs(fe);
  amr_info.unpack();

  EXPECT_EQ(amr_info.n_refined_cells(), 2u);
  EXPECT_EQ(amr_info.n_coarsened_cells(), 0u);
}
