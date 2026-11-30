// Evidence and chord-aware keyboard adapter for Gazebo Harmonic Teleop.
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <QEvent>
#include <QKeyEvent>
#include <QMetaObject>
#include <QCoreApplication>
#include <QString>
#include <QTimer>
#include <QVariant>

#include <gz/gui/Application.hh>
#include <gz/gui/MainWindow.hh>
#include <gz/gui/Plugin.hh>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/msgs/twist.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/transport/Node.hh>
#include <tinyxml2.h>

namespace qbot2e_sim
{
class TeleopEventObserver final : public gz::gui::Plugin
{
  public: void LoadConfig(const tinyxml2::XMLElement *_pluginElem) override
  {
    this->publisher = this->node.Advertise<gz::msgs::StringMsg>("/qbot2e/teleop_events");
    // Mirror observed Gazebo commands on a separate evidence topic.  The
    // established /cmd_vel interface remains untouched, avoiding a ROS/Gazebo
    // bridge feedback loop while the preflight recorder can still prove what
    // the stock GUI actually commanded.
    this->commandPublisher = this->node.Advertise<gz::msgs::StringMsg>(
        "/qbot2e/teleop_observed_commands");
    this->node.Subscribe("/cmd_vel", &TeleopEventObserver::ObserveCommand, this);
    // The same publisher provides focus-loss stopping and, when explicitly
    // configured, chord-aware keyboard commands on the established topic.
    this->safeStopPublisher = this->node.Advertise<gz::msgs::Twist>("/cmd_vel");
    this->node.Subscribe("/qbot2e/expert_goal_status",
        &TeleopEventObserver::ObserveGoalStatus, this);
    auto *window = gz::gui::App()->findChild<gz::gui::MainWindow *>()->QuickWindow();
    window->installEventFilter(this);
    if (_pluginElem != nullptr)
    {
      if (const auto *value = _pluginElem->FirstChildElement("recording_enabled"))
        value->QueryBoolText(&this->recordingEnabled);
    }
    this->ConfigureStockTeleopRange(_pluginElem);
    this->ConfigureCertificationKeyCycle(_pluginElem, window);
    // The QML card exists after Gazebo parents this plugin. Queue the initial
    // paint rather than assuming its item already exists during LoadConfig.
    QTimer::singleShot(0, this, [this]() { this->UpdateSafetyStatus(); });
  }

  public: bool eventFilter(QObject *object, QEvent *event) override
  {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const auto stampNs = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    if (event->type() == QEvent::KeyPress || event->type() == QEvent::KeyRelease)
    {
      const auto *key = static_cast<QKeyEvent *>(event);
      // Qt may represent an OS key-repeat cycle as additional press / release
      // events.  Those are not physical lifecycle boundaries and must not be
      // mistaken for an expert releasing and re-pressing a movement key.
      if (key->isAutoRepeat())
      {
        return QObject::eventFilter(object, event);
      }
      const char *name = this->KeyName(key->key());
      if (name != nullptr)
      {
        const bool pressed = event->type() == QEvent::KeyPress;
        this->Publish(pressed ? "KEYDOWN" : "KEYUP", name, stampNs);
        if (pressed)
          this->focusText = "FOCUS: ACTIVE — INPUT ARMED";
        else
          this->focusText = "FOCUS: ACTIVE — KEY RELEASE RECEIVED";
        this->focusSafe = true;
        this->UpdateSafetyStatus();
        if (this->chordKeyboardEnabled)
        {
          this->SetKeyState(key->key(), pressed);
          this->PublishChordCommand();
          // Stock Teleop keyboard input is disabled in chord mode. Consume
          // the event so another GUI shortcut cannot issue a competing Twist.
          return true;
        }
      }
    }
    else if (event->type() == QEvent::FocusOut || event->type() == QEvent::WindowDeactivate ||
             event->type() == QEvent::ApplicationDeactivate)
    {
      this->Publish("FOCUS_LOST", "", stampNs);
      this->ClearKeyState();
      this->PublishSafeStop();
      this->focusText = "FOCUS LOST — STOP SENT; INPUT LOCKED";
      this->focusSafe = false;
      this->UpdateSafetyStatus();
    }
    else if (event->type() == QEvent::FocusIn || event->type() == QEvent::WindowActivate ||
             event->type() == QEvent::ApplicationActivate)
    {
      // Regaining focus alone must not re-arm expert actions. The recorder
      // accepts a new action only after a later physical movement keydown.
      this->focusText = "FOCUS RETURNED — PRESS A MOVEMENT KEY TO RE-ARM";
      this->focusSafe = false;
      this->UpdateSafetyStatus();
    }
    return QObject::eventFilter(object, event);
  }

  private: static const char *KeyName(const int key)
  {
    switch (key)
    {
      case Qt::Key_W: return "W"; case Qt::Key_A: return "A";
      case Qt::Key_S: return "S"; case Qt::Key_D: return "D";
      case Qt::Key_Q: return "Q"; case Qt::Key_E: return "E";
      case Qt::Key_Space: return "SPACE"; default: return nullptr;
    }
  }

  private: void ConfigureStockTeleopRange(const tinyxml2::XMLElement *_pluginElem)
  {
    if (_pluginElem == nullptr)
      return;
    const auto *linearElem = _pluginElem->FirstChildElement("maximum_linear_speed_mps");
    const auto *angularElem = _pluginElem->FirstChildElement("maximum_angular_speed_radps");
    if (linearElem == nullptr || angularElem == nullptr || linearElem->GetText() == nullptr ||
        angularElem->GetText() == nullptr)
    {
      gzerr << "Teleop observer requires explicit Sim09 Teleop range configuration" << std::endl;
      return;
    }
    try
    {
      const double linear = std::stod(linearElem->GetText());
      const double angular = std::stod(angularElem->GetText());
      if (!(linear > 0.0) || !(angular > 0.0))
        throw std::invalid_argument("nonpositive range");
      this->maximumLinearSpeedMps = linear;
      this->maximumAngularSpeedRadps = angular;
      if (const auto *value = _pluginElem->FirstChildElement("chord_keyboard_control"))
        value->QueryBoolText(&this->chordKeyboardEnabled);
      for (auto *candidate : gz::gui::App()->findChildren<QObject *>())
      {
        if (std::string(candidate->metaObject()->className()) != "gz::gui::plugins::Teleop")
          continue;
        const bool linearSet = QMetaObject::invokeMethod(candidate, "SetMaxForwardVel",
            Qt::DirectConnection, Q_ARG(double, linear));
        const bool angularSet = QMetaObject::invokeMethod(candidate, "SetMaxYawVel",
            Qt::DirectConnection, Q_ARG(double, angular));
        const bool keyboardConfigured = QMetaObject::invokeMethod(candidate, "OnKeySwitch",
            Qt::DirectConnection, Q_ARG(bool, !this->chordKeyboardEnabled));
        if (linearSet && angularSet && keyboardConfigured)
        {
          gzmsg << (this->chordKeyboardEnabled ?
              "Enabled chord-aware keyboard and disabled competing stock key handler" :
              "Enabled stock Teleop keyboard")
                << "; bound Sim09 range: linear=" << linear
                << " m/s, yaw=" << angular << " rad/s" << std::endl;
          return;
        }
      }
      gzerr << "Unable to bind stock Teleop range to Sim09" << std::endl;
    }
    catch (const std::exception &error)
    {
      gzerr << "Invalid Sim09 Teleop range configuration: " << error.what() << std::endl;
    }
  }

  private: void ConfigureCertificationKeyCycle(
      const tinyxml2::XMLElement *_pluginElem, QObject *_target)
  {
    if (_pluginElem == nullptr || _target == nullptr)
      return;
    const auto *enabledElem = _pluginElem->FirstChildElement("certification_inject_key_cycle");
    if (enabledElem == nullptr || enabledElem->GetText() == nullptr ||
        std::string(enabledElem->GetText()) != "true")
      return;
    int delayMs = 1500;
    int holdMs = 250;
    bool injectFocusLoss = false;
    bool injectMappingCycle = false;
    bool injectChordCycle = false;
    if (const auto *value = _pluginElem->FirstChildElement("certification_delay_ms"))
      value->QueryIntText(&delayMs);
    if (const auto *value = _pluginElem->FirstChildElement("certification_hold_ms"))
      value->QueryIntText(&holdMs);
    if (const auto *value = _pluginElem->FirstChildElement("certification_inject_focus_loss"))
      value->QueryBoolText(&injectFocusLoss);
    if (const auto *value = _pluginElem->FirstChildElement("certification_inject_mapping_cycle"))
      value->QueryBoolText(&injectMappingCycle);
    if (const auto *value = _pluginElem->FirstChildElement("certification_inject_chord_cycle"))
      value->QueryBoolText(&injectChordCycle);
    if (delayMs < 250 || holdMs < 50 || holdMs > 1000)
    {
      gzerr << "Rejected unsafe certification key-cycle timing" << std::endl;
      return;
    }
    const std::vector<int> keys = injectMappingCycle ?
        std::vector<int>{Qt::Key_W, Qt::Key_A, Qt::Key_S, Qt::Key_D, Qt::Key_Q, Qt::Key_E} :
        std::vector<int>{Qt::Key_W};
    const int cycleMs = holdMs + 200;
    for (std::size_t index = 0; index < keys.size(); ++index)
    {
      const int key = keys[index];
      const int pressAtMs = delayMs + static_cast<int>(index) * cycleMs;
      QTimer::singleShot(pressAtMs, _target, [_target, key, holdMs]()
      {
        QCoreApplication::postEvent(_target,
            new QKeyEvent(QEvent::KeyPress, key, Qt::NoModifier, QString(), false, 1));
        QTimer::singleShot(holdMs, _target, [_target, key]()
        {
          QCoreApplication::postEvent(_target,
              new QKeyEvent(QEvent::KeyRelease, key, Qt::NoModifier, QString(), false, 1));
        });
      });
    }
    const int chordAtMs = delayMs + static_cast<int>(keys.size()) * cycleMs;
    if (injectChordCycle)
    {
      // W down -> W+A down -> A up (W remains) -> W up. This certifies both
      // compound output and release recomputation without desktop automation.
      QTimer::singleShot(chordAtMs, _target, [_target]()
      {
        QCoreApplication::postEvent(_target,
            new QKeyEvent(QEvent::KeyPress, Qt::Key_W, Qt::NoModifier, QString(), false, 1));
      });
      QTimer::singleShot(chordAtMs + holdMs, _target, [_target]()
      {
        QCoreApplication::postEvent(_target,
            new QKeyEvent(QEvent::KeyPress, Qt::Key_A, Qt::NoModifier, QString(), false, 1));
      });
      QTimer::singleShot(chordAtMs + 2 * holdMs, _target, [_target]()
      {
        QCoreApplication::postEvent(_target,
            new QKeyEvent(QEvent::KeyRelease, Qt::Key_A, Qt::NoModifier, QString(), false, 1));
      });
      QTimer::singleShot(chordAtMs + 3 * holdMs, _target, [_target]()
      {
        QCoreApplication::postEvent(_target,
            new QKeyEvent(QEvent::KeyRelease, Qt::Key_W, Qt::NoModifier, QString(), false, 1));
      });
    }
    if (injectFocusLoss)
    {
      const int focusAtMs = chordAtMs + (injectChordCycle ? 4 * holdMs : 0) + 300;
      QTimer::singleShot(focusAtMs, _target, [_target]()
      {
        QCoreApplication::postEvent(_target, new QEvent(QEvent::WindowDeactivate));
      });
    }
    gzmsg << "Armed opt-in Qt W key-cycle certification hook; focus_loss="
          << injectFocusLoss << ", mapping_cycle=" << injectMappingCycle
          << ", chord_cycle=" << injectChordCycle << std::endl;
  }

  private: void Publish(const char *kind, const char *key, const long long stampNs)
  {
    gz::msgs::StringMsg message;
    const auto sequence = ++this->eventSequence;
    message.set_data(std::string("{\"event_seq\":") + std::to_string(sequence) +
      ",\"event\":\"" + kind + "\",\"key\":\"" + key +
      "\",\"clock_domain\":\"STEADY_MONOTONIC_NS\",\"timestamp_ns\":" + std::to_string(stampNs) + "}");
    this->publisher.Publish(message);
  }

  private: void UpdateSafetyStatus()
  {
    auto *item = this->PluginItem();
    if (item == nullptr)
      return;
    const QString recording = this->goalReached ?
        "GOAL REACHED — RECORDING: OFF" : this->recordingEnabled ?
        "RECORDING: ON (EXPERT SESSION)" : "RECORDING: OFF";
    QMetaObject::invokeMethod(item, "setSafetyStatus", Qt::QueuedConnection,
        Q_ARG(QVariant, QVariant(recording)),
        Q_ARG(QVariant, QVariant(QString::fromStdString(this->focusText))),
        Q_ARG(QVariant, QVariant(this->focusSafe)));
  }

  private: void PublishSafeStop()
  {
    gz::msgs::Twist stop;
    stop.mutable_linear()->set_x(0.0);
    stop.mutable_linear()->set_y(0.0);
    stop.mutable_linear()->set_z(0.0);
    stop.mutable_angular()->set_x(0.0);
    stop.mutable_angular()->set_y(0.0);
    stop.mutable_angular()->set_z(0.0);
    this->safeStopPublisher.Publish(stop);
  }

  private: void SetKeyState(const int key, const bool pressed)
  {
    switch (key)
    {
      case Qt::Key_W: this->wPressed = pressed; break;
      case Qt::Key_A: this->aPressed = pressed; break;
      case Qt::Key_S: this->sPressed = pressed; break;
      case Qt::Key_D: this->dPressed = pressed; break;
      case Qt::Key_Q: this->qPressed = pressed; break;
      case Qt::Key_E: this->ePressed = pressed; break;
      case Qt::Key_Space: this->ClearKeyState(); break;
      default: break;
    }
  }

  private: void ClearKeyState()
  {
    this->wPressed = false;
    this->aPressed = false;
    this->sPressed = false;
    this->dPressed = false;
    this->qPressed = false;
    this->ePressed = false;
  }

  private: void PublishChordCommand()
  {
    gz::msgs::Twist command;
    const int forward = static_cast<int>(this->wPressed) - static_cast<int>(this->sPressed);
    const int left = static_cast<int>(this->aPressed) - static_cast<int>(this->dPressed);
    const int vertical = static_cast<int>(this->qPressed) - static_cast<int>(this->ePressed);
    command.mutable_linear()->set_x(forward * this->maximumLinearSpeedMps);
    command.mutable_linear()->set_y(0.0);
    command.mutable_linear()->set_z(vertical * this->maximumVerticalSpeedMps);
    command.mutable_angular()->set_x(0.0);
    command.mutable_angular()->set_y(0.0);
    command.mutable_angular()->set_z(left * this->maximumAngularSpeedRadps);
    this->safeStopPublisher.Publish(command);
  }

  private: void ObserveCommand(const gz::msgs::Twist &_command)
  {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const auto stampNs = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    gz::msgs::StringMsg evidence;
    const auto sequence = ++this->commandSequence;
    evidence.set_data(std::string("{\"command_seq\":") + std::to_string(sequence) +
      ",\"source_key_event_seq\":" + std::to_string(this->eventSequence) +
      ",\"clock_domain\":\"STEADY_MONOTONIC_NS\",\"timestamp_ns\":" + std::to_string(stampNs) +
      ",\"linear_x_mps\":" + std::to_string(_command.linear().x()) +
      ",\"linear_z_mps\":" + std::to_string(_command.linear().z()) +
      ",\"angular_z_radps\":" + std::to_string(_command.angular().z()) + "}");
    this->commandPublisher.Publish(evidence);
    if (sequence == 1)
      gzdbg << "QBot2e teleop command evidence active on /cmd_vel\n";
  }

  private: void ObserveGoalStatus(const gz::msgs::StringMsg &_status)
  {
    const bool goal = _status.data().find("\"event\":\"GOAL_REACHED\"") != std::string::npos;
    const bool collision = _status.data().find("\"event\":\"COLLISION_TERMINATED\"") != std::string::npos;
    if (!goal && !collision)
      return;
    this->recordingEnabled = false;
    this->goalReached = goal;
    this->ClearKeyState();
    this->PublishSafeStop();
    this->focusText = goal
      ? "GOAL REACHED — GREEN MARKER COMPLETE; RECORDING OFF"
      : "COLLISION — SESSION TERMINATED; RECORDING OFF";
    this->focusSafe = goal;
    this->UpdateSafetyStatus();
  }

  private: gz::transport::Node node;
  private: gz::transport::Node::Publisher publisher;
  private: gz::transport::Node::Publisher commandPublisher;
  private: gz::transport::Node::Publisher safeStopPublisher;
  private: std::uint64_t eventSequence{0};
  private: std::uint64_t commandSequence{0};
  private: bool chordKeyboardEnabled{false};
  private: bool recordingEnabled{false};
  private: bool goalReached{false};
  private: bool focusSafe{true};
  private: std::string focusText{"FOCUS: WAITING FOR INPUT"};
  private: bool wPressed{false};
  private: bool aPressed{false};
  private: bool sPressed{false};
  private: bool dPressed{false};
  private: bool qPressed{false};
  private: bool ePressed{false};
  private: double maximumLinearSpeedMps{0.5};
  private: double maximumAngularSpeedRadps{1.57};
  private: double maximumVerticalSpeedMps{1.0};
};
}

GZ_ADD_PLUGIN(qbot2e_sim::TeleopEventObserver, gz::gui::Plugin)
