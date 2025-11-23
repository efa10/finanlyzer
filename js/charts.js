document.addEventListener("DOMContentLoaded", function () {
  if (typeof finalValues !== "undefined") {
    var data = [{
      x: ['Revenue', 'Net Profit', 'Debt Ratio'],
      y: finalValues,
      type: 'bar',
      marker: { color: ['#a9866b', '#c4a484', '#d8b9a3'] }
    }];

    var layout = {
      title: 'Financial KPIs Overview',
      yaxis: { title: 'Value', tickformat: ',' },
      xaxis: { title: 'Metrics' },
      paper_bgcolor: '#F6EFE7',
      plot_bgcolor: '#FFFFFF'
    };

    Plotly.newPlot('chartDiv', data, layout);
  }
});
