#pragma once

#include <deal.II/base/types.h>

#include <deal.II/distributed/cell_data_transfer.h>
#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/vector.h>

#include <meltpooldg/utilities/conditional_ostream.hpp>

#include <memory>
#include <string>
#include <vector>

namespace MeltPoolDG::AMR
{
  /**
   * @brief Global information on a mesh and on the DoFHandlers attached to it for the console
   * output.
   */
  template <typename number>
  struct MeshInfo
  {
    /// Number of active cells.
    dealii::types::global_cell_index n_cells = 0;

    /// A vector storing the number of DoFs of each DoFHandler registered in AMRInfo. The index is
    /// the index of the DoFHandler in the order of the calls of AMRInfo::add_dof_handler().
    std::vector<dealii::types::global_dof_index> n_dofs;

    /// Minimum cell size in m, i.e., the minimum cell diameter divided by sqrt(dim).
    number min_cell_size = 0.;

    /// Maximum cell size in m, i.e., the maximum cell diameter divided by sqrt(dim).
    number max_cell_size = 0.;
  };

  /**
   * @brief Information on a mesh, on the DoFHandlers attached to it and on its refinements for the
   * console output.
   *
   * The mesh is given by a triangulation. The DoFHandlers defined on it are registered with
   * add_dof_handler(), each under its own label. The cell counts and cell sizes belong to the
   * triangulation and are printed once, while the number of DoFs is printed in one row per
   * DoFHandler.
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
   * mesh after the refinement, it has to be called after the DoFs of all registered DoFHandlers are
   * distributed on the new mesh.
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
     * @param tria Triangulation whose mesh is described. Refinements can only be recorded if it is
     * a dealii::parallel::distributed::Triangulation.
     */
    explicit AMRInfo(const dealii::Triangulation<dim> &tria);

    /**
     * @brief Register a DoFHandler whose number of DoFs is reported.
     *
     * The number of DoFs is printed in a row with the label "DoFs <label>". An empty @p label
     * gives the row label "DoFs", which is meant for the case of a single DoFHandler. The row label
     * has to fit into the label column of 20 characters, so @p label should have at most 15
     * characters.
     *
     * Register all DoFHandlers before any of the other functions is called. Otherwise, the mesh
     * information before and after a refinement would refer to different sets of DoFHandlers.
     *
     * @param label Label of the DoFHandler in the console output, e.g., "ls" or "vel".
     * @param dof_handler DoFHandler whose number of DoFs is reported. It has to be defined on the
     * triangulation passed to the constructor and has to outlive this object.
     */
    void
    add_dof_handler(const std::string &label, const dealii::DoFHandler<dim> &dof_handler);

    /**
     * @brief Collect the global information on the current mesh.
     *
     * The number of DoFs is collected for each registered DoFHandler. The cell sizes are computed
     * in the same way as in ScratchData. This requires communication, so the function has to be
     * called on all MPI processes.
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
     * after the DoFs of all registered DoFHandlers are distributed on the new mesh. The counts are
     * summed over all MPI processes, so the function has to be called on all of them.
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
     * on all MPI processes. For the DoFHandlers "ls", "vel" and "p", the output looks as follows
     *
     * @verbatim
     * |  Mesh                                    operation_name |
     * |    cells               : 400                            |
     * |    DoFs ls             : 1681                           |
     * |    DoFs vel            : 3362                           |
     * |    DoFs p              : 441                            |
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
     * For the DoFHandlers "ls", "vel" and "p", the output looks as follows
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
     * |    DoFs ls             : 1893          2031                                          |
     * |    DoFs vel            : 3786          4062                                          |
     * |    DoFs p              : 503           540                                           |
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
    /// Triangulation whose mesh is described.
    const dealii::Triangulation<dim> &tria;

    /// A vector storing the labels of the registered DoFHandlers. The index is the index of the
    /// DoFHandler in the order of the calls of add_dof_handler().
    std::vector<std::string> dof_handler_labels;

    /// A vector storing pointers to the registered DoFHandlers. The index is the index of the
    /// DoFHandler in the order of the calls of add_dof_handler(), the same as in
    /// dof_handler_labels.
    std::vector<const dealii::DoFHandler<dim> *> dof_handlers;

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
