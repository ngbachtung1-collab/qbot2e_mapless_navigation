import QtQuick 2.9
Item {
  id: root
  width: 340
  height: 88

  property string recordingText: "RECORDING: OFF"
  property string focusText: "FOCUS: WAITING FOR INPUT"
  property bool focusSafe: true

  function setSafetyStatus(recording, focus, safe) {
    recordingText = recording
    focusText = focus
    focusSafe = safe
  }

  Rectangle {
    anchors.fill: parent
    radius: 4
    color: "#263238"
    border.width: 1
    border.color: parent.focusSafe ? "#43a047" : "#e53935"

    Column {
      anchors.fill: parent
      anchors.margins: 10
      spacing: 8

      Text {
        text: root.recordingText
        color: root.recordingText.indexOf("GOAL REACHED") >= 0 ? "#69f0ae" :
               root.recordingText.indexOf("ON") >= 0 ? "#ffca28" : "#b0bec5"
        font.bold: true
        font.pixelSize: 16
      }
      Text {
        text: root.focusText
        color: root.focusSafe ? "#81c784" : "#ef9a9a"
        font.bold: true
        font.pixelSize: 13
        wrapMode: Text.WordWrap
        width: parent.width
      }
    }
  }
}
