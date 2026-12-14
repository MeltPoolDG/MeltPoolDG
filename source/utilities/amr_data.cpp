#include <meltpooldg/utilities/amr_data.hpp>
//
#include <deal.II/base/exceptions.h>

namespace MeltPoolDG
{
  template <typename number>
  void
  AdaptiveMeshingData<number>::add_parameters(dealii::ParameterHandler &prm)
  {
    prm.enter_subsection("adaptive meshing");
    {
      prm.add_parameter("do amr",
                        do_amr,
                        "Set this parameter to true to activate adaptive meshing");
      prm.add_parameter("do not modify boundary cells",
                        do_not_modify_boundary_cells,
                        "Set this parameter to true to not refine/coarsen along boundaries.");
      prm.add_parameter("upper perc to refine",
                        upper_perc_to_refine,
                        "Defines the (upper) percentage of elements that should be refined");
      prm.add_parameter("lower perc to coarsen",
                        lower_perc_to_coarsen,
                        "Defines the (lower) percentage of elements that should be coarsened");
      prm.add_parameter(
        "max grid refinement level",
        max_grid_refinement_level,
        "Defines the number of maximum refinement steps one grid cell will be undergone.");
      prm.add_parameter(
        "min grid refinement level",
        min_grid_refinement_level,
        "Defines the number of minimum refinement steps one grid cell will be undergone.");
      prm.add_parameter("n initial refinement cycles",
                        n_initial_refinement_cycles,
                        "Defines the number of initial refinements.");
      prm.add_parameter("every n step",
                        every_n_step,
                        "Defines at every nth step the amr should be performed.");
      prm.add_parameter(
        "min cells marked to refine",
        min_cells_marked_for_refinement,
        "Minimum number of cells that must be marked for refinement/coarsening before the mesh is updated.");
      prm.add_parameter(
        "min indicator threshold to refine cell",
        indicator_min_value_to_mark_for_refinement,
        "Minimum indicator value required for a cell to be considered for refinement.");
      prm.add_parameter(
        "solution transfer average values",
        solution_transfer_average_values,
        "Set this parameter to true to average the contribututions to the same DoF coming from different cells during solution transfer.");
      prm.add_parameter(
        "strategies",
        strategies,
        "List of comma separated AMR strategies that decide whether cells are refined or coarsened. A cell is flagged for refinement if any of the strategies flags it. Available options are 'indicator' and 'surface'.");
    }
    prm.leave_subsection();
  }

  template <typename number>
  void
  AdaptiveMeshingData<number>::post(const unsigned int global_refinements,
                                    const bool         load_restart_data)
  {
    // set the min grid refinement level if not user-specified
    if (min_grid_refinement_level == -1)
      min_grid_refinement_level = global_refinements;
    AssertThrow(min_grid_refinement_level >= 0,
                dealii::ExcMessage("min_grid_refinement_level must be >= 0"));
    // do not allow initial refinement cycles in case of restart load
    if (load_restart_data)
      n_initial_refinement_cycles = 0;
  }

  template struct AdaptiveMeshingData<double>;
} // namespace MeltPoolDG
