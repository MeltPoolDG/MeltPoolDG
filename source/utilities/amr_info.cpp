#include <deal.II/base/exceptions.h>
#include <deal.II/base/geometry_info.h>
#include <deal.II/base/mpi.h>

#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>

#include <meltpooldg/utilities/amr_info.hpp>
#include <meltpooldg/utilities/journal.hpp>

#include <cmath>
#include <iomanip>
#include <sstream>
#include <vector>

namespace MeltPoolDG::AMR
{
  namespace
  {
    /// Width of the labels.
    constexpr unsigned int label_width = 20;

    /// Width of the value columns of AMRInfo::print_refinement_info().
    constexpr unsigned int column_width = 14;

    /**
     * @brief Format a cell size in scientific notation with four digits.
     *
     * @param cell_size Cell size in m.
     *
     * @return The formatted cell size.
     */
    template <typename number>
    std::string
    format_cell_size(const number cell_size)
    {
      std::ostringstream str;
      str << std::scientific << std::setprecision(4) << cell_size;
      return str.str();
    }

    /**
     * @brief Print one row of the mesh information, consisting of a label and one or more values
     * in columns.
     *
     * @param pcout Output stream used for the console output.
     * @param label Label of the row.
     * @param values Values printed next to each other after the label.
     */
    void
    print_row(const ConditionalOStream       &pcout,
              const std::string              &label,
              const std::vector<std::string> &values)
    {
      std::ostringstream str;
      str << "   " << std::left << std::setw(label_width) << label << ": ";
      for (const std::string &value : values)
        str << std::setw(column_width) << value;
      Journal::print_line(pcout, str.str());
    }

    /**
     * @brief Get the complete label of the row.
     *
     * @param dof_handler_label Label of the DoFHandler.
     *
     * @return "DoFs" if @p dof_handler_label is empty and "DoFs <dof_handler_label>" otherwise.
     */
    std::string
    dof_row_label(const std::string &dof_handler_label)
    {
      if (dof_handler_label.empty())
        return "DoFs";
      return "DoFs " + dof_handler_label;
    }

    /**
     * @brief Cast @p tria to a dealii::parallel::distributed::Triangulation.
     *
     * @param tria Triangulation to be cast.
     *
     * @return The cast triangulation.
     *
     * @throws If @p tria is not a dealii::parallel::distributed::Triangulation.
     */
    template <int dim>
    const dealii::parallel::distributed::Triangulation<dim> &
    to_distributed_triangulation(const dealii::Triangulation<dim> &tria)
    {
      const dealii::parallel::distributed::Triangulation<dim> *distributed_tria =
        dynamic_cast<const dealii::parallel::distributed::Triangulation<dim> *>(&tria);
      AssertThrow(distributed_tria,
                  dealii::ExcMessage("Counting the refined and coarsened cells requires a "
                                     "dealii::parallel::distributed::Triangulation."));
      return *distributed_tria;
    }
  } // namespace

  template <int dim, typename number>
  AMRInfo<dim, number>::AMRInfo(const dealii::Triangulation<dim> &tria)
    : tria(tria)
  {}

  template <int dim, typename number>
  void
  AMRInfo<dim, number>::add_dof_handler(const std::string             &label,
                                        const dealii::DoFHandler<dim> &dof_handler)
  {
    Assert(&dof_handler.get_triangulation() == &tria,
           dealii::ExcMessage(
             "The DoFHandler has to be defined on the triangulation passed to AMRInfo."));

    dof_handler_labels.push_back(label);
    dof_handlers.push_back(&dof_handler);
  }

  template <int dim, typename number>
  MeshInfo<number>
  AMRInfo<dim, number>::collect_mesh_info() const
  {
    MeshInfo<number> info;
    info.n_cells = tria.n_global_active_cells();
    info.n_dofs.reserve(dof_handlers.size());
    for (const dealii::DoFHandler<dim> *dof_handler : dof_handlers)
      info.n_dofs.push_back(dof_handler->n_dofs());
    info.min_cell_size =
      static_cast<number>(dealii::GridTools::minimal_cell_diameter(tria) / std::sqrt(dim));
    info.max_cell_size =
      static_cast<number>(dealii::GridTools::maximal_cell_diameter(tria) / std::sqrt(dim));
    return info;
  }

  template <int dim, typename number>
  void
  AMRInfo<dim, number>::prepare_for_coarsening_and_refinement()
  {
    const dealii::parallel::distributed::Triangulation<dim> &distributed_tria =
      to_distributed_triangulation(tria);

    mesh_info_before = collect_mesh_info();

    cell_levels_before.reinit(tria.n_active_cells());
    for (const typename dealii::Triangulation<dim>::active_cell_iterator &cell :
         tria.active_cell_iterators())
      if (cell->is_locally_owned())
        cell_levels_before[cell->active_cell_index()] = cell->level();

    cell_level_transfer = std::make_unique<
      dealii::parallel::distributed::CellDataTransfer<dim, dim, dealii::Vector<float>>>(
      distributed_tria);
    cell_level_transfer->prepare_for_coarsening_and_refinement(cell_levels_before);
  }

  template <int dim, typename number>
  void
  AMRInfo<dim, number>::unpack()
  {
    Assert(cell_level_transfer,
           dealii::ExcMessage(
             "Call prepare_for_coarsening_and_refinement() before the refinement and unpack()."));

    dealii::Vector<float> transferred_cell_levels(tria.n_active_cells());
    cell_level_transfer->unpack(transferred_cell_levels);
    cell_level_transfer.reset();

    dealii::types::global_cell_index n_locally_owned_children_of_refined_cells  = 0;
    dealii::types::global_cell_index n_locally_owned_parents_of_coarsened_cells = 0;
    for (const typename dealii::Triangulation<dim>::active_cell_iterator &cell :
         tria.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const float level_before = transferred_cell_levels[cell->active_cell_index()];
          if (static_cast<float>(cell->level()) > level_before)
            ++n_locally_owned_children_of_refined_cells;
          else if (static_cast<float>(cell->level()) < level_before)
            ++n_locally_owned_parents_of_coarsened_cells;
        }

    const MPI_Comm mpi_comm = tria.get_mpi_communicator();
    n_refined = dealii::Utilities::MPI::sum(n_locally_owned_children_of_refined_cells, mpi_comm) /
                dealii::GeometryInfo<dim>::max_children_per_cell;
    n_coarsened =
      dealii::Utilities::MPI::sum(n_locally_owned_parents_of_coarsened_cells, mpi_comm) *
      dealii::GeometryInfo<dim>::max_children_per_cell;

    mesh_info_after = collect_mesh_info();
  }

  template <int dim, typename number>
  dealii::types::global_cell_index
  AMRInfo<dim, number>::n_refined_cells() const
  {
    return n_refined;
  }

  template <int dim, typename number>
  dealii::types::global_cell_index
  AMRInfo<dim, number>::n_coarsened_cells() const
  {
    return n_coarsened;
  }

  template <int dim, typename number>
  void
  AMRInfo<dim, number>::print_mesh_info(const ConditionalOStream &pcout,
                                        const std::string        &title,
                                        const std::string        &operation_name) const
  {
    const MeshInfo<number> info = collect_mesh_info();

    Journal::print_line(pcout, " " + title, operation_name);
    print_row(pcout, "cells", {std::to_string(info.n_cells)});
    for (unsigned int i = 0; i < dof_handler_labels.size(); ++i)
      print_row(pcout, dof_row_label(dof_handler_labels[i]), {std::to_string(info.n_dofs[i])});
    print_row(pcout, "min cell size", {format_cell_size(info.min_cell_size)});
    print_row(pcout, "max cell size", {format_cell_size(info.max_cell_size)});
  }

  template <int dim, typename number>
  void
  AMRInfo<dim, number>::print_refinement_info(const ConditionalOStream &pcout,
                                              const std::string        &operation_name) const
  {
    Assert(mesh_info_before.n_dofs.size() == dof_handler_labels.size() and
             mesh_info_after.n_dofs.size() == dof_handler_labels.size(),
           dealii::ExcMessage("Record the refinement with prepare_for_coarsening_and_refinement() "
                              "and unpack() after all DoFHandlers are registered."));

    // close the current box and separate the box of the refinement from it
    Journal::print_decoration_line(pcout);
    pcout << std::endl;

    Journal::print_line_with_decoration(pcout, " Mesh refinement", operation_name);
    print_row(pcout, "cells refined", {std::to_string(n_refined)});
    print_row(pcout, "cells coarsened", {std::to_string(n_coarsened)});
    Journal::print_line(pcout);

    std::ostringstream column_header;
    column_header << "   " << std::left << std::setw(label_width + 2) << ""
                  << std::setw(column_width) << "before"
                  << "after";
    Journal::print_line(pcout, column_header.str());

    print_row(pcout,
              "cells",
              {std::to_string(mesh_info_before.n_cells), std::to_string(mesh_info_after.n_cells)});
    for (unsigned int i = 0; i < dof_handler_labels.size(); ++i)
      print_row(pcout,
                dof_row_label(dof_handler_labels[i]),
                {std::to_string(mesh_info_before.n_dofs[i]),
                 std::to_string(mesh_info_after.n_dofs[i])});
    print_row(pcout,
              "min cell size",
              {format_cell_size(mesh_info_before.min_cell_size),
               format_cell_size(mesh_info_after.min_cell_size)});
    print_row(pcout,
              "max cell size",
              {format_cell_size(mesh_info_before.max_cell_size),
               format_cell_size(mesh_info_after.max_cell_size)});

    Journal::print_decoration_line(pcout);
    pcout << std::endl;
  }

  template class AMRInfo<1, double>;
  template class AMRInfo<2, double>;
  template class AMRInfo<3, double>;
} // namespace MeltPoolDG::AMR
