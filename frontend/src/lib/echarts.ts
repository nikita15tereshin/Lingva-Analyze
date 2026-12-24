import { BarChart, PieChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'

// Регистрируем только нужные модули ECharts (меньше бандл).
use([BarChart, PieChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer])
