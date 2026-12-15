#pragma once

#include <deal.II/base/types.h>

#include <deal.II/distributed/cell_data_transfer.h>
#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/vector.h>

#include <meltpooldg/utilities/conditional_ostream.hpp>

#include <memory>
#include <string>

namespace MeltPoolDG::AMR
{
  /**
   * @brief Global information on a mesh for the console output.
   */
  template <typename number>
  struct MeshInfo
  {
    /// Number of active cells.
    dealii::types::global_cell_index n_cells = 0;

    /// Number of DoFs.
    dealii::types::global_dof_index n_dofs = 0;

    /// Minimum cell size in m, i.e., the minimum cell diameter divided by sqrt(dim).
    number min_cell_size = 0.;

    /// Maximum cell size in m, i.e., the maximum cell diameter divided by sqrt(dim).
    number max_cell_size = 0.;
  };

  /**
   * @brief Information on the mesh of a DoFHandler and on its refinements for the console output.
   *
   * The class prints the current mesh with print_mesh_info(). For a refinement, it records the
   * mesh before and after the refinement and counts the refined and coarsened cells, which
   * print_refinement_info() prints afterwards.
   *
   * The refinement flags are not suited for counting, since p4est only coarsens complete families
   * of cells and refines additional cells to keep the 2:1 balance after the flags are set. Instead,
   * prepare_for_coarsening_and_refinement() stores the level of each locally owned cell and
   * attaches it to the triangulation with a dealii::parallel::distributed::CellDataTransfer. After
   * the refinement, unpack() compares the transferred levels with the levels of the new cells. A
   * cell one level finer than before is a child of a refined cell, and a cell one level coarser
   * than before is the parent of coarsened cells.
   *
   * The functions are called in the same order as the ones of dealii::SolutionTransfer, i.e.,
   * prepare_for_coarsening_and_refinement() before and unpack() after
   * dealii::Triangulation::execute_coarsening_and_refinement(). Since unpack() also records the
   * mesh after the refinement, it has to be called after the DoFs are distributed on the new mesh.
   *
   * @note The object can be used for several refinements in a row.
   */
  template <int dim, typename number>
  class AMRInfo
  {
  public:
    /**
     * @brief Constructor.
     *
     * @param dof_handler DoFHandler whose mesh is described. Refinements can only be recorded if
     * its triangulation is a dealii::parallel::distributed::Triangulation.
     */
    explicit AMRInfo(const dealii::DoFHandler<dim> &dof_handler);

    /**
     * @brief Collect the global information on the current mesh.
     *
     * The cell sizes are computed in the same way as in ScratchData. This requires communication,
     * so the function has to be called on all MPI processes.
     *
     * @return The collected mesh information.
     */
    MeshInfo<number>
    collect_mesh_info() const;

    /**
     * @brief Record the mesh before the refinement, store the levels of the locally owned cells and
     * attach them to the triangulation.
     *
     * Call this function before dealii::Triangulation::execute_coarsening_and_refinement().
     *
     * @throws If the triangulation is not a dealii::parallel::distributed::Triangulation.
     */
    void
    prepare_for_coarsening_and_refinement();

    /**
     * @brief Receive the levels from before the refinement, count the refined and coarsened cells
     * and record the mesh after the refinement.
     *
     * Call this function after dealii::Triangulation::execute_coarsening_and_refinement() and
     * after the DoFs are distributed on the new mesh. The counts are summed over all MPI processes,
     * so the function has to be called on all of them.
     */
    void
    unpack();

    /**
     * @brief Get the number of cells that were refined in the last refinement.
     *
     * @return The number of refined cells, summed over all MPI processes.
     */
    dealii::types::global_cell_index
    n_refined_cells() const;

    /**
     * @brief Get the number of cells that were coarsened in the last refinement.
     *
     * @return The number of cells that were merged into their parents, summed over all MPI
     * processes.
     */
    dealii::types::global_cell_index
    n_coarsened_cells() const;

    /**
     * @brief Print a block with the information on the current mesh to the console.
     *
     * The mesh information is collected with collect_mesh_info(), so the function has to be called
     * on all MPI processes. The output looks as follows
     *
     * @verbatim
     * |  Mesh                                    operation_name |
     * |    cells               : 400                            |
     * |    DoFs                : 18000                          |
     * |    min cell size       : 2.0000e-06                     |
     * |    max cell size       : 2.0000e-06                     |
     * @endverbatim
     *
     * @param pcout Output stream used for the console output.
     * @param title Title of the block.
     * @param operation_name Identifier printed right-aligned in the title line.
     */
    void
    print_mesh_info(const ConditionalOStream &pcout,
                    const std::string        &title,
                    const std::string        &operation_name) const;

    /**
     * @brief Print a block with the changes of the last refinement to the console.
     *
     * The output looks as follows
     *
     * @verbatim
     * +--------------------------------------------------------------------------------------+
     * |  Mesh refinement                                                      operation_name |
     * +--------------------------------------------------------------------------------------+
     * |    cells refined       : 11                                                          |
     * |    cells coarsened     : 0                                                           |
     * |                                                                                      |
     * |                          before        after                                         |
     * |    cells               : 457           490                                           |
     * |    DoFs                : 20565         22050                                         |
     * |    min cell size       : 2.5000e-07    2.5000e-07                                    |
     * |    max cell size       : 2.0000e-06    2.0000e-06                                    |
     * +--------------------------------------------------------------------------------------+
     * @endverbatim
     *
     * @param pcout Output stream used for the console output.
     * @param operation_name Identifier printed right-aligned in the header.
     */
    void
    print_refinement_info(const ConditionalOStream &pcout, const std::string &operation_name) const;

  private:
    /// DoFHandler whose mesh is described.
    const dealii::DoFHandler<dim> &dof_handler;

    /// Mesh information before the last refinement.
    MeshInfo<number> mesh_info_before;

    /// Mesh information after the last refinement.
    MeshInfo<number> mesh_info_after;

    /// A vector storing the level of each locally owned cell before the refinement. The index is
    /// the active cell index of the cell. The entries of the other cells are zero.
    dealii::Vector<float> cell_levels_before;

    /// Transfer of the cell levels from before the refinement to the new cells.
    std::unique_ptr<
      dealii::parallel::distributed::CellDataTransfer<dim, dim, dealii::Vector<float>>>
      cell_level_transfer;

    /// Number of cells that were refined in the last refinement.
    dealii::types::global_cell_index n_refined = 0;

    /// Number of cells that were coarsened in the last refinement.
    dealii::types::global_cell_index n_coarsened = 0;
  };
} // namespace MeltPoolDG::AMR
