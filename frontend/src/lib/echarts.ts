import { BarChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'

// Регистрируем только реально используемые модули ECharts (bar-график дашборда).
use([BarChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer])
